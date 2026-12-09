//! Three component mixture model

use ndarray::{Array1, ArrayView1};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::{
    functions::{
        likelihood::log_normalised_gaussian_s2,
        numerical::{log_diff_exp, log_sum_exp_slice},
        priors::{ln_prior_normal, gamma_log_prior}, //lnprior_normal_var
    },
    log_likelihood::{LogLikelihoodModel, ParameterTransformerConfig, Parametrised},
};

pub fn integrate_gaussian(
    x1: f64,
    x2: f64,
    mu: f64,
    sigma: f64,
) -> f64 {
    assert!(sigma > 0.0, "Gaussian Integral -- Sigma (={sigma}) must be positive");

    let normal = Normal::new(mu, sigma)
        .expect("Invalid Gaussian parameters");

    normal.cdf(x2) - normal.cdf(x1)
}

/// Fit density profile of RC -- 1 peak
pub struct C27virac2RhoM2ELM {
    ks: Array1<f64>,
    w_rc: Array1<f64>,
    ks_min: f64,
    ks_max: f64,

    softplus: Vec<usize>,
    logistic: Vec<usize>,
    ordinal: Vec<usize>,
}

impl C27virac2RhoM2ELM {
    /// Constructor
    pub fn new(ks: Array1<f64>, w_rc: Array1<f64>, ks_min: f64, ks_max: f64) -> Self {
        Self {
            ks,
            w_rc,
            ks_min,
            ks_max,

            softplus: vec![0, 1, 2, 5, 6, 7],
            logistic: vec![3, 8],
            ordinal: vec![4, 6],
        }
    }
}

/// Parameters of this model:
/// - 0:  Nexp      :: yield of the exponential
/// - 1:  alpha     :: exponential scale height
/// 
/// - 2:  Ngauss    :: yield of the gaussian component
/// - 3:  w_gauss1  :: fractional weight of the left-most gaussian component
/// 
/// - 4:  mu_1      :: mean of RC Gaussian component
/// - 5:  sigma_1   :: standard deviation of RC gaussian
/// 
/// - 6:  mu_2      :: mean of RC Gaussian component
/// - 7:  sigma_2   :: standard deviation of RC gaussian
/// 
/// - 8: alpha     :: hyper-parameter for dirichlet-prior
impl Parametrised for C27virac2RhoM2ELM {
    fn get_n_parameters(&self) -> usize {
        9
    }
}

impl ParameterTransformerConfig for C27virac2RhoM2ELM {
    const HAS_LOGISTIC: bool = true;
    const HAS_SOFTPLUS: bool = true;
    const HAS_TANH: bool = false;
    const HAS_ORDSEQ: bool = true;
    const HAS_STICK_BREAK: bool = false;

    fn logistic(&self) -> &[usize] {
        &self.logistic
    }

    fn softplus(&self) -> &[usize] {
        &self.softplus
    }

    fn ordseq(&self) -> &[usize] {
        &self.ordinal
    }
}

impl LogLikelihoodModel for C27virac2RhoM2ELM {
    fn log_likelihood(&self, parameters: ArrayView1<f64>) -> anyhow::Result<f64> {
        // exponential
        let n_exp = parameters[0]; // yield of exponential 
        let alpha = parameters[1]; // exponential scale height

        // gaussian
        let n_gauss = parameters[2];
        let w_gauss1 = parameters[3];
        let w_gauss2 = 1_f64 - w_gauss1;

        // -- left gaussian
        let mu_1 = parameters[4];
        let sigma_1 = parameters[5];
        let var_1 = sigma_1 * sigma_1;

        // right gaussian
        let mu_2 = parameters[6];
        let sigma_2 = parameters[7];
        let var_2 = sigma_2 * sigma_2;

        // hyper-parameters
        let alpha_hyper = parameters[8];

        // individual gaussian yields
        let n_gauss1 = w_gauss1 * n_gauss;
        let n_gauss2 = (1_f64 - w_gauss1) * n_gauss;

        // integral of the exponential function
        let log_exp_int = -alpha.ln() + log_diff_exp(alpha * self.ks_max, alpha * self.ks_min)?;
        let ln_g1_integral = integrate_gaussian(self.ks_min, self.ks_max, mu_1, sigma_1).ln();
        let ln_g2_integral = integrate_gaussian(self.ks_min, self.ks_max, mu_2, sigma_2).ln();

        // take logarithm of component weights
        let ln_n_exp = n_exp.ln();
        let ln_n_gauss1 = n_gauss1.ln();
        let ln_n_gauss2 = n_gauss2.ln();

        let mut ll = 0.0;

        // priors
        ln_prior_normal(alpha, 0.62_f64, 0.3_f64, &mut ll);

        ln_prior_normal(mu_2, mu_1, 1_f64, &mut ll);
        ln_prior_normal(var_2, 3_f64, 1_f64, &mut ll);

        // this penalises larger 2nd component weights
        ln_prior_normal(w_gauss2, 0.0_f64, alpha_hyper, &mut ll);

        // // prior on gaussian mixture weights -- dirichlet
        // ll += dirichlet_log_prior(
        //     &[n_gauss1 / n_gauss, n_gauss2 / n_gauss],
        //     alpha_dirichlet,
        // );

        // hyper-prior on alpha to allow the model to determine whether to allow mixed distributions
        ll += gamma_log_prior(alpha_hyper, 4_f64, 40_f64);

        // log-likelihood contribution
        ll -= n_exp + n_gauss; // this term comes from the poisson process formalism
        // it replaces the constraint that weights sum to 1

        for (ks, w) in self.ks.iter().zip(self.w_rc.iter()) {
            let ll_exp = ln_n_exp + (alpha * *ks - log_exp_int);
            let ll_comp1 = ln_n_gauss1 + log_normalised_gaussian_s2(*ks, mu_1, var_1) - ln_g1_integral;
            let ll_comp2 = ln_n_gauss2 + log_normalised_gaussian_s2(*ks, mu_2, var_2) - ln_g2_integral;

            let ll_mix = log_sum_exp_slice(&[ll_exp, ll_comp1, ll_comp2]);

            ll += w * ll_mix
        }

        Ok(ll)
    }
}
