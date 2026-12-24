//! Declarative Triton kernel launches (forebay.kernel.Kernel; run by forebay_augment::kernel_exec): which
//! arrays and numbers a kernel receives, the outputs to allocate and the grid, as data. Shapes,
//! scalars and grids are small postfix expressions over the inputs' shapes, evaluated per batch in
//! Rust; built-in executors and user kernels use the same spec.
use crate::augment::spec;

/// An expression step (Python: forebay._forebay.ExprKind). Leaves push a value; operators pop two.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum ExprKind {
    /// `value`.
    Const,
    /// Input `input`'s size along `axis` (negative: from the end).
    Dim,
    /// Input `input`'s element count.
    Numel,
    /// The batch's sample count (positions).
    Samples,
    Add,
    Sub,
    Mul,
    /// Floor division.
    Div,
    /// Ceiling division.
    Cdiv,
    Min,
    Max,
}

spec! {
    /// One expression step.
    ExprOp {
        kind: ExprKind,
        input: u32,
        axis: i32,
        value: i64,
    }
}

/// Evaluate a postfix expression over the inputs' shapes and the sample count.
pub fn eval(ops: &[ExprOp], shapes: &[Vec<i64>], samples: i64) -> Result<i64, String> {
    let mut st: Vec<i64> = Vec::with_capacity(4);
    let input = |o: &ExprOp| -> Result<&Vec<i64>, String> {
        shapes.get(o.input as usize).ok_or(format!(
            "kernel expression: input {} of {}",
            o.input,
            shapes.len()
        ))
    };
    for o in ops {
        let v = match o.kind {
            ExprKind::Const => o.value,
            ExprKind::Samples => samples,
            ExprKind::Numel => input(o)?.iter().product(),
            ExprKind::Dim => {
                let s = input(o)?;
                let a = if o.axis < 0 {
                    s.len() as i64 + o.axis as i64
                } else {
                    o.axis as i64
                };
                *s.get(a as usize).filter(|_| a >= 0).ok_or(format!(
                    "kernel expression: axis {} of input {} with shape {s:?}",
                    o.axis, o.input
                ))?
            }
            k => {
                let (b, a) = (st.pop(), st.pop());
                let (Some(a), Some(b)) = (a, b) else {
                    return Err(format!("kernel expression: {k:?} needs two operands"));
                };
                if matches!(k, ExprKind::Div | ExprKind::Cdiv) && b == 0 {
                    return Err("kernel expression: division by zero".into());
                }
                match k {
                    ExprKind::Add => a + b,
                    ExprKind::Sub => a - b,
                    ExprKind::Mul => a * b,
                    ExprKind::Div => a.div_euclid(b),
                    ExprKind::Cdiv => (a + b - 1).div_euclid(b),
                    ExprKind::Min => a.min(b),
                    _ => a.max(b),
                }
            }
        };
        st.push(v);
    }
    match st.as_slice() {
        [v] => Ok(*v),
        _ => Err(format!("kernel expression leaves {} values", st.len())),
    }
}

spec! {
    /// One output dimension: an expression, or (splat) input `input`'s dims [start, stop)
    /// (negative: from the end; stop 0 with a negative start, or past the rank: to the end).
    ShapeItem {
        expr: Vec<ExprOp>,
        splat: Option<(u32, i32, i32)>,
    }
}

/// The output shape from its items.
pub fn shape(items: &[ShapeItem], shapes: &[Vec<i64>], samples: i64) -> Result<Vec<i64>, String> {
    let mut out = Vec::new();
    for it in items {
        match it.splat {
            Some((i, a, b)) => {
                let s = shapes
                    .get(i as usize)
                    .ok_or(format!("kernel shape: input {i}"))?;
                let n = s.len() as i32;
                let fix = |x: i32, end: bool| {
                    if x < 0 || (end && x == 0 && a < 0) {
                        n + x
                    } else {
                        x
                    }
                };
                let (a, b) = (fix(a, false), fix(b, true).min(n));
                if !(0 <= a && a <= b && b <= n) {
                    return Err(format!(
                        "kernel shape: dims [{a}, {b}) of input {i} with shape {s:?}"
                    ));
                }
                out.extend_from_slice(&s[a as usize..b as usize]);
            }
            None => out.push(eval(&it.expr, shapes, samples)?),
        }
    }
    Ok(out)
}

/// What a kernel argument is bound to (Python: forebay._forebay.BindKind).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum BindKind {
    /// Input `index`'s data pointer (GPU: made contiguous if it is not; host: uploaded).
    Input,
    /// Input `index`'s own data pointer, never copied: the kernel takes its strides (GPU only).
    InputRaw,
    /// Output `index`'s data pointer.
    Output,
    /// Host table `index` given by the caller (Rust executors' per-batch draws), uploaded.
    Table,
    /// `expr` as int32.
    Int32,
    /// `expr` as int64.
    Int64,
    /// `value` as float32.
    Float32,
    /// The executor's seed (int64).
    Seed,
    /// The batch's positions (int64 [samples], uploaded).
    Positions,
}

spec! {
    /// One kernel argument.
    Binding {
        kind: BindKind,
        index: u32,
        expr: Vec<ExprOp>,
        value: f64,
    }
}

spec! {
    /// An output to allocate: dtype name ("float32", "uint8", ...), shape, zero-filled first or
    /// not, and whether it is returned (else scratch for later launches).
    OutputSpec {
        dtype: String,
        shape: Vec<ShapeItem>,
        zero: bool,
        returned: bool,
    }
}

spec! {
    /// One launch: the registered kernel (`{N}` in the name: input N's dtype, short form: f32,
    /// bf16, u8, ...), its arguments in order (the kernel's non-constexpr parameters) and grid.
    Launch {
        kernel: String,
        args: Vec<Binding>,
        grid: Vec<Vec<ExprOp>>,
    }
}

spec! {
    /// A stage of launches over shared inputs and outputs, in order on one stream.
    #[derive(Default)]
    KernelSpec {
        outputs: Vec<OutputSpec>,
        launches: Vec<Launch>,
    }
}

impl KernelSpec {
    pub fn validate(&self, n_inputs: usize, n_tables: usize) -> Result<(), String> {
        for l in &self.launches {
            if l.grid.is_empty() || l.grid.len() > 3 {
                return Err(format!("kernel {}: grid of 1 to 3 dims", l.kernel));
            }
            for a in &l.args {
                let (n, what) = match a.kind {
                    BindKind::Input | BindKind::InputRaw => (n_inputs, "input"),
                    BindKind::Output => (self.outputs.len(), "output"),
                    BindKind::Table => (n_tables, "table"),
                    _ => continue,
                };
                if a.index as usize >= n {
                    return Err(format!("kernel {}: {what} {} of {n}", l.kernel, a.index));
                }
            }
        }
        Ok(())
    }
}

// Builders for specs made in Rust (built-in executors build one per batch from their draws).

impl ExprOp {
    pub fn constant(v: i64) -> ExprOp {
        ExprOp {
            kind: ExprKind::Const,
            input: 0,
            axis: 0,
            value: v,
        }
    }
}

impl Binding {
    fn of(kind: BindKind, index: u32, expr: Vec<ExprOp>, value: f64) -> Binding {
        Binding {
            kind,
            index,
            expr,
            value,
        }
    }
    pub fn input(i: u32) -> Binding {
        Binding::of(BindKind::Input, i, vec![], 0.0)
    }
    pub fn input_raw(i: u32) -> Binding {
        Binding::of(BindKind::InputRaw, i, vec![], 0.0)
    }
    pub fn output(i: u32) -> Binding {
        Binding::of(BindKind::Output, i, vec![], 0.0)
    }
    pub fn table(i: u32) -> Binding {
        Binding::of(BindKind::Table, i, vec![], 0.0)
    }
    pub fn int32(v: i64) -> Binding {
        Binding::of(BindKind::Int32, 0, vec![ExprOp::constant(v)], 0.0)
    }
    pub fn int64(v: i64) -> Binding {
        Binding::of(BindKind::Int64, 0, vec![ExprOp::constant(v)], 0.0)
    }
    pub fn float32(v: f64) -> Binding {
        Binding::of(BindKind::Float32, 0, vec![], v)
    }
}

impl OutputSpec {
    /// An output of constant `shape`; `returned` false: scratch for later launches.
    pub fn new(dtype: &str, shape: &[i64], zero: bool, returned: bool) -> OutputSpec {
        OutputSpec {
            dtype: dtype.to_string(),
            shape: shape
                .iter()
                .map(|&d| ShapeItem {
                    expr: vec![ExprOp::constant(d)],
                    splat: None,
                })
                .collect(),
            zero,
            returned,
        }
    }
}

impl Launch {
    pub fn new(kernel: &str, args: Vec<Binding>, grid: [u32; 3]) -> Launch {
        Launch {
            kernel: kernel.to_string(),
            args,
            grid: grid
                .iter()
                .map(|&g| vec![ExprOp::constant(g as i64)])
                .collect(),
        }
    }
}

impl KernelSpec {
    /// Add an output; its index for [`Binding::output`].
    pub fn output(&mut self, o: OutputSpec) -> u32 {
        self.outputs.push(o);
        self.outputs.len() as u32 - 1
    }
}

/// Host tables for a spec made in Rust: each array's bytes, bound by [`Binding::table`].
#[derive(Default)]
pub struct Tables(pub Vec<Vec<u8>>);

impl Tables {
    /// Add `v`; its index.
    pub fn put<T: Copy>(&mut self, v: &[T]) -> u32 {
        // SAFETY: T is a plain number type; its bytes are copied as is.
        let b = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        self.0.push(b.to_vec());
        self.0.len() as u32 - 1
    }

    pub fn slices(&self) -> Vec<&[u8]> {
        self.0.iter().map(|v| v.as_slice()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(kind: ExprKind, input: u32, axis: i32, value: i64) -> ExprOp {
        ExprOp {
            kind,
            input,
            axis,
            value,
        }
    }

    #[test]
    fn expressions_and_shapes() {
        let shapes = vec![vec![32, 98, 2], vec![32, 3, 256, 256]];
        // cdiv(dim(1, -2) // 4 * dim(1, -1) // 4, 256)
        let e = [
            op(ExprKind::Dim, 1, -2, 0),
            op(ExprKind::Const, 0, 0, 4),
            op(ExprKind::Div, 0, 0, 0),
            op(ExprKind::Dim, 1, -1, 0),
            op(ExprKind::Const, 0, 0, 4),
            op(ExprKind::Div, 0, 0, 0),
            op(ExprKind::Mul, 0, 0, 0),
            op(ExprKind::Const, 0, 0, 256),
            op(ExprKind::Cdiv, 0, 0, 0),
        ];
        assert_eq!(eval(&e, &shapes, 32), Ok(16));
        assert_eq!(
            eval(&[op(ExprKind::Numel, 0, 0, 0)], &shapes, 32),
            Ok(32 * 98 * 2)
        );
        let items = [
            ShapeItem {
                expr: vec![],
                splat: Some((0, 0, -1)),
            },
            ShapeItem {
                expr: vec![op(ExprKind::Const, 0, 0, 64)],
                splat: None,
            },
        ];
        assert_eq!(shape(&items, &shapes, 32), Ok(vec![32, 98, 64]));
        let tail = [ShapeItem {
            expr: vec![],
            splat: Some((1, -2, 0)),
        }];
        assert_eq!(shape(&tail, &shapes, 32), Ok(vec![256, 256]));
        assert!(eval(&[op(ExprKind::Dim, 0, 5, 0)], &shapes, 1).is_err());
        assert!(eval(&[op(ExprKind::Add, 0, 0, 0)], &shapes, 1).is_err());
    }
}
