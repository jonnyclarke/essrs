//! Model that fits the density in distance modulus space

use ndarray::{Array1, ArrayView1, Array2, Axis};

use crate::{
    functions::{likelihood::log_normalised_gaussian, transforms::softplus::softplus}, log_likelihood::{LogLikelihoodModel, ParameterTransformerConfig, Parametrised},
};

const N_SPLINE_BASIS: usize = 9;

/// Fit a spline to density distribution
pub struct C27virac2RhoMuSpline {
    n_rc: Array1<f64>,
    n_rc_err: Array1<f64>,
    lf_conv: Array2<f64>,
    spline_basis: Array2<f64>,

    softplus: Vec<usize>,
}

impl C27virac2RhoMuSpline {
    /// Constructor
    pub fn new(n_rc: Array1<f64>, n_rc_err: Array1<f64>, lf_conv: Array2<f64>, spline_basis: Array2<f64>) -> Self {
        let softplus: Vec<usize> = (0..N_SPLINE_BASIS).collect();
        Self {
            n_rc,
            n_rc_err,
            lf_conv,
            spline_basis,

            softplus
        }
    }
}

impl Parametrised for C27virac2RhoMuSpline {
    fn get_n_parameters(&self) -> usize {
        N_SPLINE_BASIS
    }
}

impl ParameterTransformerConfig for C27virac2RhoMuSpline {
    const HAS_LOGISTIC: bool = false;
    const HAS_SOFTPLUS: bool = true;
    const HAS_TANH: bool = false;
    const HAS_ORDSEQ: bool = false;
    const HAS_STICK_BREAK: bool = false;

    fn softplus(&self) -> &[usize] {
        &self.softplus
    }
}

impl LogLikelihoodModel for C27virac2RhoMuSpline {
    fn log_likelihood(&self, parameters: ArrayView1<f64>) -> anyhow::Result<f64> {

        // do the spline interpolation
        let weights = (&self.spline_basis * &parameters.insert_axis(Axis(0))).sum_axis(Axis(1));
        // map the densities into positive number space
        // let weights = weights.mapv(|x| softplus(x).unwrap());
        if weights.iter().any(|x| x < &0.0_f64) {
            return Ok(f64::NEG_INFINITY)
        }

        let rho_ks: Array1<f64> = (&self.lf_conv * &weights.insert_axis(Axis(1)))
            .sum_axis(Axis(0));

        let mut ll = 0.0;

        for (&w, (&e, &lf)) in self.n_rc.iter().zip(self.n_rc_err.iter().zip(rho_ks.iter())) {
            ll += log_normalised_gaussian(lf, w, e)
        }

        Ok(ll)
    }
}
