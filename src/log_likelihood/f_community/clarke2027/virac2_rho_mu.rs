//! Model that fits the density in distance modulus space

use ndarray::{Array1, ArrayView1, Array2, Axis, s};

use crate::{
    functions::{likelihood::log_normalised_gaussian, priors::gamma_log_prior}, log_likelihood::{LogLikelihoodModel, ParameterTransformerConfig, Parametrised},
};

const N_DIST_MOD_BINS: usize = 40;
const N_PARAMETERS: usize = N_DIST_MOD_BINS + 1;


/// Log smoothness prior based on second finite differences.
///
/// `values`:       Function values in each bin.
/// `bin_width`:    Uniform spacing between bins.
/// `sigma_curvature`: Allowed standard deviation of the second derivative.
///
/// Returns the log prior, up to an additive constant.
/// Assumes sigma_curvature is fixed.
fn log_smoothness_prior(
    values: &[f64],
    bin_width: f64,
    tau: f64,
) -> f64 {

    if values.len() < 3
        || bin_width <= 0.0
        || tau <= 0.0
        || !tau.is_finite()
    {
        return f64::NEG_INFINITY;
    }

    let h2 = bin_width * bin_width;
    let mut penalty = 0.0;

    for i in 1..values.len() - 1 {
        let d2 = (
            values[i + 1]
            - 2.0 * values[i]
            + values[i - 1]
        ) / h2;

        penalty += d2 * d2;
    }

    let n_diff = (values.len() - 2) as f64;

    0.5 * n_diff * tau.ln()
        - 0.5 * tau * penalty
}



/// Fit density profile of RC -- 1 peak
pub struct C27virac2RhoMu {
    n_rc: Array1<f64>,
    n_rc_err: Array1<f64>,
    lf_conv: Array2<f64>,

    softplus: Vec<usize>,
    // logistic: Vec<usize>,
    // ordinal: Vec<usize>,
    // stick_break: Vec<usize>,
}

impl C27virac2RhoMu {
    /// Constructor
    pub fn new(n_rc: Array1<f64>, n_rc_err: Array1<f64>, lf_conv: Array2<f64>) -> Self {
        let pidx: Vec<usize> = (0..N_PARAMETERS).collect();
        Self {
            n_rc,
            n_rc_err,
            lf_conv,

            softplus: pidx,
        }
    }
}

impl Parametrised for C27virac2RhoMu {
    fn get_n_parameters(&self) -> usize {
        N_PARAMETERS
    }
}

impl ParameterTransformerConfig for C27virac2RhoMu {
    const HAS_LOGISTIC: bool = false;
    const HAS_SOFTPLUS: bool = true;
    const HAS_TANH: bool = false;
    const HAS_ORDSEQ: bool = false;
    const HAS_STICK_BREAK: bool = false;

    // fn logistic(&self) -> &[usize] {
    //     &self.logistic
    // }

    fn softplus(&self) -> &[usize] {
        &self.softplus
    }

    // fn ordseq(&self) -> &[usize] {
    //     &self.ordinal
    // }

    // fn stick_break(&self) -> &[usize] {
    //     &self.stick_break
    // }
}

impl LogLikelihoodModel for C27virac2RhoMu {
    fn log_likelihood(&self, parameters: ArrayView1<f64>) -> anyhow::Result<f64> {

        let tau = parameters[N_DIST_MOD_BINS];
        let weights = parameters.slice(s![..N_DIST_MOD_BINS]);

        if weights.iter().any(|x| *x < 0.0_f64) {
            panic!("weight is less than 0")
        }

        let rho_ks: Array1<f64> = (&self.lf_conv * &weights.insert_axis(Axis(1)))
            .sum_axis(Axis(0));

        // now normalise the weights for the prior
        let sum_weight = weights.sum();
        let norm_weights = weights.mapv(|x| x / sum_weight);
        let pslice = norm_weights.as_slice().unwrap();

        let mut ll = 0.0;

        ll += log_smoothness_prior(pslice, 0.1_f64, tau);
        ll += gamma_log_prior(tau, 0.5, 10.0_f64);

        for (&w, (&e, &lf)) in self.n_rc.iter().zip(self.n_rc_err.iter().zip(rho_ks.iter())) {
            ll += log_normalised_gaussian(lf, w, e)
        }

        Ok(ll)
    }
}
