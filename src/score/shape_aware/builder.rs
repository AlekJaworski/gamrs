//! `ShapeInnerBuilder` and its implementation, `PirlsInnerBuilder`.

use std::marker::PhantomData;

use ndarray::{Array1, Array2};

use crate::family::Family;
use crate::inner::{CholeskySolver, GaussianInnerFit, LinearSolver, PirlsInner, PirlsOpts};
use crate::traits::{InnerSolver, Link, Loss, VarianceFn};

/// Build an `InnerSolver` from a freshly shape-synced family + the score's
/// owned design fields. The score body uses this to rebuild the inner per
/// outer probe (shape params shift every probe; the inner must see the
/// current family).
pub trait ShapeInnerBuilder<
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    S: LinearSolver = CholeskySolver,
>
{
    type Inner: InnerSolver<Fit = GaussianInnerFit<S>>;

    fn build(
        &self,
        family: Family<L, K, V>,
        x_design: crate::inner::DesignMatrix,
        y: Array1<f64>,
        prior_weights: Option<Array1<f64>>,
        s_list: std::sync::Arc<[Array2<f64>]>,
        opts: PirlsOpts,
    ) -> Self::Inner;
}

/// Unit-struct builder for `PirlsInner<L, K, V, S>`. The `S` parameter
/// is resolved from the score's `ShapeAwareEnvelopeScore<…, S>` type
/// context — the builder itself stays stateless.
#[derive(Clone, Copy, Default)]
pub struct PirlsInnerBuilder;

impl<L, K, V, S> ShapeInnerBuilder<L, K, V, S> for PirlsInnerBuilder
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    S: LinearSolver,
{
    type Inner = PirlsInner<L, K, V, S>;

    fn build(
        &self,
        family: Family<L, K, V>,
        x_design: crate::inner::DesignMatrix,
        y: Array1<f64>,
        prior_weights: Option<Array1<f64>>,
        s_list: std::sync::Arc<[Array2<f64>]>,
        opts: PirlsOpts,
    ) -> Self::Inner {
        PirlsInner {
            x_design,
            y,
            prior_weights,
            s_list,
            family,
            opts,
            _solver: PhantomData,
        }
    }
}
