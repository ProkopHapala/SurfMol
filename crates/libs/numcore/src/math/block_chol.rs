//! Sparse LDLᵀ factorization of symmetric positive definite matrices made of 3×3 blocks (one block row per atom).
//! The pattern is fixed: `new` does the ordering (minimum degree) and lists every update once; `clear` → `add` → `factor` → `solve` then never allocate.
//! For molecules the factor is about as sparse as the matrix itself (chains: no growth at all), see notes/designs/2026-12-27_smoothed_sampling_stiff_dofs.md §6.3.
use numtypes::{Mat3d, Vec3d};
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::cmp::Reverse;

pub type Block = [f64; 9]; // row-major

/// Where the block (i,j) is stored. `t`: stored transposed.
#[derive(Copy, Clone, Debug, Default)]
pub struct Slot { pub k: u32, pub t: bool }

#[derive(Clone)]
pub struct BlockChol {
    pub n: usize,
    perm: Vec<u32>,           // elimination position -> original index
    ipos: Vec<u32>,           // original index -> elimination position
    cp: Vec<u32>,             // column pointers into ri, for the off-diagonal blocks
    ri: Vec<u32>,             // row (elimination position) of each off-diagonal block, ascending within a column
    tgt: Vec<u32>,            // target of every update, in the order `factor` makes them
    v: Vec<Block>,            // n diagonal blocks (inverted by `factor`), then the off-diagonal ones
    y: Vec<Vec3d>,
    slots: HashMap<(u32, u32), u32>, // (row, col) positions -> index in v; used only during setup
}

#[inline(always)] fn mul(a: &Block, b: &Block) -> Block { let mut c = [0.0; 9]; for i in 0..3 { for j in 0..3 { c[3*i+j] = a[3*i]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j]; } } c }
#[inline(always)] fn sub_mul_t(c: &mut Block, a: &Block, b: &Block) { for i in 0..3 { for j in 0..3 { c[3*i+j] -= a[3*i]*b[3*j] + a[3*i+1]*b[3*j+1] + a[3*i+2]*b[3*j+2]; } } } // c -= a bᵀ
#[inline(always)] fn mv(a: &Block, x: Vec3d) -> Vec3d { Vec3d::new(a[0]*x.x + a[1]*x.y + a[2]*x.z, a[3]*x.x + a[4]*x.y + a[5]*x.z, a[6]*x.x + a[7]*x.y + a[8]*x.z) }
#[inline(always)] fn mtv(a: &Block, x: Vec3d) -> Vec3d { Vec3d::new(a[0]*x.x + a[3]*x.y + a[6]*x.z, a[1]*x.x + a[4]*x.y + a[7]*x.z, a[2]*x.x + a[5]*x.y + a[8]*x.z) }

impl BlockChol {
    /// `pairs`: all (i,j), i != j, that will ever get a block. Duplicates are fine.
    pub fn new(n: usize, pairs: &[(u32, u32)]) -> Self {
        let mut adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        for &(i, j) in pairs { assert!((i as usize) < n && (j as usize) < n && i != j, "BlockChol::new: bad pair ({i},{j}) for n={n}"); adj[i as usize].insert(j); adj[j as usize].insert(i); }
        // minimum degree: always eliminate the block with fewest remaining neighbors and connect these to each other
        let mut heap: BinaryHeap<Reverse<(usize, u32)>> = (0..n).map(|i| Reverse((adj[i].len(), i as u32))).collect();
        let (mut perm, mut ipos, mut cols) = (Vec::with_capacity(n), vec![u32::MAX; n], Vec::with_capacity(n));
        while let Some(Reverse((deg, i))) = heap.pop() {
            if ipos[i as usize] != u32::MAX || deg != adj[i as usize].len() { continue; } // outdated entry
            ipos[i as usize] = perm.len() as u32; perm.push(i); let nb: Vec<u32> = std::mem::take(&mut adj[i as usize]).into_iter().collect();
            for &a in &nb { let s = &mut adj[a as usize]; s.remove(&i); for &b in &nb { if a != b { s.insert(b); } } heap.push(Reverse((s.len(), a))); }
            cols.push(nb);
        }
        assert_eq!(perm.len(), n, "BlockChol::new: ordering incomplete");
        let (mut cp, mut ri, mut slots) = (vec![0u32], Vec::new(), HashMap::new());
        for k in 0..n { slots.insert((k as u32, k as u32), k as u32); }
        for (k, nb) in cols.iter().enumerate() {
            let mut r: Vec<u32> = nb.iter().map(|&a| ipos[a as usize]).collect(); r.sort_unstable();
            for i in r { debug_assert!(i as usize > k); slots.insert((i, k as u32), (n + ri.len()) as u32); ri.push(i); }
            cp.push(ri.len() as u32);
        }
        let mut tgt = Vec::new();
        for k in 0..n { let c = &ri[cp[k] as usize..cp[k + 1] as usize]; for p in 0..c.len() { for q in 0..=p { tgt.push(slots[&(c[p], c[q])]); } } }
        let v = vec![[0.0; 9]; n + ri.len()]; Self { n, perm, ipos, cp, ri, tgt, v, y: vec![Vec3d::default(); n], slots }
    }
    /// Pattern for other implementations: position -> index, index -> position, column pointers, rows, targets of updates.
    pub fn pattern(&self) -> [&[u32]; 5] { [&self.perm, &self.ipos, &self.cp, &self.ri, &self.tgt] }
    /// Number of stored blocks and of block updates per factorization (cost measure).
    pub fn size(&self) -> (usize, usize) { (self.v.len(), self.tgt.len()) }
    /// Setup only (hash lookup): storage of block (i,j). Panics if the pair was not announced in `new`.
    pub fn slot(&self, i: usize, j: usize) -> Slot {
        let (a, b) = (self.ipos[i], self.ipos[j]); let t = a < b; let key = if t { (b, a) } else { (a, b) };
        Slot { k: *self.slots.get(&key).unwrap_or_else(|| panic!("BlockChol::slot: pair ({i},{j}) is not in the pattern")), t }
    }
    #[inline(always)] pub fn clear(&mut self) { self.v.fill([0.0; 9]); }
    #[inline(always)] pub fn add(&mut self, s: Slot, m: &Block) { let a = &mut self.v[s.k as usize]; if s.t { for i in 0..3 { for j in 0..3 { a[3*i+j] += m[3*j+i]; } } } else { for i in 0..9 { a[i] += m[i]; } } }
    /// Add c · a bᵀ to the block.
    #[inline(always)] pub fn add_outer(&mut self, s: Slot, c: f64, a: Vec3d, b: Vec3d) { let (a, b) = if s.t { (b, a) } else { (a, b) }; let (a, b) = (a * c, [b.x, b.y, b.z]); let m = &mut self.v[s.k as usize]; for j in 0..3 { m[j] += a.x*b[j]; m[3+j] += a.y*b[j]; m[6+j] += a.z*b[j]; } }
    #[inline(always)] pub fn add_diag(&mut self, i: usize, c: f64) { let m = &mut self.v[self.ipos[i] as usize]; m[0] += c; m[4] += c; m[8] += c; }
    #[inline(always)] pub fn add_diag_block(&mut self, i: usize, b: &Block) { let m = &mut self.v[self.ipos[i] as usize]; for k in 0..9 { m[k] += b[k]; } }
    /// y = A x with the assembled matrix, before `factor`.
    pub fn mul(&self, x: &[Vec3d], y: &mut [Vec3d]) {
        for k in 0..self.n { let i = self.perm[k] as usize; y[i] = mv(&self.v[k], x[i]); }
        for k in 0..self.n { let i = self.perm[k] as usize; let mut s = Vec3d::default(); for p in self.cp[k] as usize..self.cp[k + 1] as usize { let j = self.perm[self.ri[p] as usize] as usize; let b = &self.v[self.n + p]; y[j].add(mv(b, x[i])); s.add(mtv(b, x[j])); } y[i].add(s); }
    }
    /// Inverted diagonal blocks of the assembled matrix, before `factor`, in the original order.
    pub fn diag_inv(&self, d: &mut [Mat3d]) { for k in 0..self.n { let b = &self.v[k]; d[self.perm[k] as usize] = Mat3d::new(Vec3d::new(b[0], b[3], b[6]), Vec3d::new(b[3], b[4], b[7]), Vec3d::new(b[6], b[7], b[8])).inverse(); } } // as `factor`: only the lower part is valid
    /// Factorize in place. Panics if the matrix is not positive definite: callers must assemble only positive terms plus inertia.
    pub fn factor(&mut self) {
        let n = self.n; let mut it = 0;
        let (d, l) = self.v.split_at_mut(n);
        for k in 0..n {
            let m = d[k]; let (a, b, c, e, f, g) = (m[0], m[3], m[6], m[4], m[7], m[8]); // symmetric, lower part
            let (c00, c01, c02) = (e*g - f*f, c*f - b*g, b*f - c*e); let det = a*c00 + b*c01 + c*c02; let m2 = a*e - b*b;
            assert!(a > 0.0 && m2 > 0.0 && det > 0.0, "BlockChol::factor: not positive definite at atom {} (pivot {k} of {n}): minors {a:.3e} {m2:.3e} {det:.3e}, block {m:?}", self.perm[k]);
            let i = 1.0 / det; let inv = [c00*i, c01*i, c02*i, c01*i, (a*g - c*c)*i, (b*c - a*f)*i, c02*i, (b*c - a*f)*i, m2*i]; d[k] = inv;
            let (p0, p1) = (self.cp[k] as usize, self.cp[k + 1] as usize); if p0 == p1 { continue; }
            // rows of this column lie before every target in a later column, so the column can be read while targets are written
            let (col, rest) = l[p0..].split_at_mut(p1 - p0); let mut w = [[0.0; 9]; 1];
            for p in 0..col.len() {
                w[0] = mul(&col[p], &inv); let rp = self.ri[p0 + p] as usize;
                for q in 0..p { let t = self.tgt[it] as usize - n - p1; it += 1; sub_mul_t(&mut rest[t], &w[0], &col[q]); }
                it += 1; sub_mul_t(&mut d[rp], &w[0], &col[p]);
            }
            for b in col.iter_mut() { *b = mul(b, &inv); }
        }
        debug_assert_eq!(it, self.tgt.len());
    }
    /// x = A⁻¹ b with the current factor. `b` and `x` in the original order.
    pub fn solve(&mut self, b: &[Vec3d], x: &mut [Vec3d]) {
        let n = self.n; assert!(b.len() == n && x.len() == n, "BlockChol::solve: b {} x {} n {n}", b.len(), x.len());
        let y = &mut self.y; let l = &self.v[n..];
        for k in 0..n { y[k] = b[self.perm[k] as usize]; }
        for k in 0..n { let yk = y[k]; for p in self.cp[k] as usize..self.cp[k + 1] as usize { y[self.ri[p] as usize].sub(mv(&l[p], yk)); } }
        for k in (0..n).rev() { let mut s = mv(&self.v[k], y[k]); for p in self.cp[k] as usize..self.cp[k + 1] as usize { s.sub(mtv(&l[p], y[self.ri[p] as usize])); } y[k] = s; }
        for k in 0..n { x[self.perm[k] as usize] = y[k]; }
    }
}

/// a bᵀ·c as a block.
#[inline(always)] pub fn outer(c: f64, a: Vec3d, b: Vec3d) -> Block { let a = a * c; [a.x*b.x, a.x*b.y, a.x*b.z, a.y*b.x, a.y*b.y, a.y*b.z, a.z*b.x, a.z*b.y, a.z*b.z] }
#[inline(always)] pub fn from_mat(m: &Mat3d) -> Block { *m.array() }

#[cfg(test)]
mod tests {
    use super::*;
    /// Random sparse SPD matrices: residual of the solution, against the dense matrix kept separately.
    #[test] fn solves_random_spd() {
        let mut s = 12345u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0 };
        for (n, extra) in [(1, 0), (2, 1), (30, 0), (40, 25), (25, 200)] {
            let mut pairs: Vec<(u32, u32)> = (1..n as u32).map(|i| (i, ((rnd() * 0.5 + 0.5) * i as f64) as u32)).collect(); // random tree
            for _ in 0..extra { let (i, j) = (((rnd()*0.5+0.5)*n as f64) as u32, ((rnd()*0.5+0.5)*n as f64) as u32); if i != j { pairs.push((i, j)); } }
            let mut c = BlockChol::new(n, &pairs); let m = 3 * n; let mut a = vec![0.0; m * m];
            for i in 0..n { c.add_diag(i, 0.01); for k in 0..3 { a[(3*i+k)*(m+1)] += 0.01; } }
            for &(i, j) in &pairs { let (i, j) = (i as usize, j as usize); let g = [Vec3d::new(rnd(), rnd(), rnd()), Vec3d::new(rnd(), rnd(), rnd())]; let id = [i, j];
                for p in 0..2 { for q in 0..2 { if p != q && q > p { continue; } let b = outer(3.0, g[p], g[q]); if p == q { c.add_diag_block(id[p], &b); } else { let sl = c.slot(id[p], id[q]); c.add(sl, &b); } } }
                for p in 0..2 { for q in 0..2 { let b = outer(3.0, g[p], g[q]); for u in 0..3 { for v in 0..3 { a[(3*id[p]+u)*m + 3*id[q]+v] += b[3*u+v]; } } } } }
            let b: Vec<Vec3d> = (0..n).map(|_| Vec3d::new(rnd(), rnd(), rnd())).collect(); let mut x = b.clone(); c.factor(); c.solve(&b, &mut x);
            let (xf, bf): (&[f64], &[f64]) = (bytemuck::cast_slice(&x), bytemuck::cast_slice(&b)); let err = (0..m).map(|i| ((0..m).map(|j| a[i*m+j]*xf[j]).sum::<f64>() - bf[i]).abs()).fold(0.0, f64::max);
            println!("n={n} extra={extra}: blocks {:?}, residual {err:.1e}", c.size()); assert!(err < 1e-9, "n={n}: residual {err:.3e}");
        }
    }
}
