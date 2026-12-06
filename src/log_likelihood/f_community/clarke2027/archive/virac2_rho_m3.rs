//! Three component mixture model

use ndarray::{Array1, ArrayView1};

use crate::{
    functions::{
        likelihood::log_normalised_gaussian_s2,
        numerical::{log_diff_exp, log_sum_exp_slice},
        priors::{dirichlet_log_prior, lnprior_normal_var, gamma_log_prior},
    },
    log_likelihood::{LogLikelihoodModel, ParameterTransformerConfig, Parametrised},
};

/// Fit density profile of RC -- 1 peak
pub struct C27virac2RhoM3 {
    ks: Array1<f64>,
    w_rc: Array1<f64>,
    ks_min: f64,
    ks_max: f64,

    softplus: Vec<usize>,
    logistic: Vec<usize>,
    ordinal: Vec<usize>,
    stick_break: Vec<usize>,
}

impl C27virac2RhoM3 {
    /// Constructor
    pub fn new(ks: Array1<f64>, w_rc: Array1<f64>, ks_min: f64, ks_max: f64) -> Self {
        Self {
            ks,
            w_rc,
            ks_min,
            ks_max,

            softplus: vec![1, 4, 7, 9, 6, 8],
            logistic: vec![0, 2, 5, 10],
            ordinal: vec![3, 6, 8],
            stick_break: vec![0, 2, 5],
        }
    }
}

/// Parameters of this model:
/// - 0:  pi_0      :: weight of the exponential
/// - 1:  alpha     :: exponential scale height
/// - 2:  pi_1      :: weight of the left-most gaussian
/// - 3:  mu_1      :: mean of RC Gaussian component
/// - 4:  sigma_1   :: standard deviation of RC gaussian
/// - 5:  pi_2      :: weight of the left-most gaussian
/// - 6:  mu_2      :: mean of RC Gaussian component
/// - 7:  sigma_2   :: standard deviation of RC gaussian
/// - 8:  mu_3      :: mean of RC Gaussian component
/// - 9:  sigma_4   :: standard deviation of RC gaussian
/// - 10: alpha     :: hyper-parameter for dirichlet-prior
impl Parametrised for C27virac2RhoM3 {
    fn get_n_parameters(&self) -> usize {
        11
    }
}

impl ParameterTransformerConfig for C27virac2RhoM3 {
    const HAS_LOGISTIC: bool = true;
    const HAS_SOFTPLUS: bool = true;
    const HAS_TANH: bool = false;
    const HAS_ORDSEQ: bool = true;
    const HAS_STICK_BREAK: bool = true;

    fn logistic(&self) -> &[usize] {
        &self.logistic
    }

    fn softplus(&self) -> &[usize] {
        &self.softplus
    }

    fn ordseq(&self) -> &[usize] {
        &self.ordinal
    }

    fn stick_break(&self) -> &[usize] {
        &self.stick_break
    }
}

impl LogLikelihoodModel for C27virac2RhoM3 {
    fn log_likelihood(&self, parameters: ArrayView1<f64>) -> anyhow::Result<f64> {
        // exponential
        let pi_exp = parameters[0]; // fractional weight of exponential 
        let alpha = parameters[1]; // exponential scale height

        // left most gaussian
        let pi_1 = parameters[2];
        let mu_1 = parameters[3];
        let var_1 = parameters[4] * parameters[4];

        // central gaussian
        let pi_2 = parameters[5];
        let mu_2 = parameters[6];
        let var_2 = parameters[7] * parameters[7];

        // right most gaussian
        let pi_3 = 1_f64 - (pi_exp + pi_1 + pi_2);
        let mu_3 = parameters[8];
        let var_3 = parameters[9] * parameters[9];

        // hyper-parameters
        let alpha_dirichlet = parameters[10];

        // integral of the exponential function
        let log_exp_int = -alpha.ln() + log_diff_exp(alpha * self.ks_max, alpha * self.ks_min)?;

        // take logarithm of component weights
        let ln_pi_exp = pi_exp.ln();
        let ln_pi_1 = pi_1.ln();
        let ln_pi_2 = pi_2.ln();
        let ln_pi_3 = pi_3.ln();
        let pi_mix_norm = pi_1 + pi_2 + pi_3;

        let mut ll = 0.0;

        // priors
        lnprior_normal_var(mu_1, 12.8, 0.04, &mut ll);
        lnprior_normal_var(mu_2, 13.3, 0.04, &mut ll);
        lnprior_normal_var(mu_3, 13.8, 0.04, &mut ll);

        lnprior_normal_var(var_1, 0.4, 0.01, &mut ll);
        lnprior_normal_var(var_2, 0.4, 0.01, &mut ll);
        lnprior_normal_var(var_3, 0.4, 0.01, &mut ll);

        // prior on gaussian mixture weights -- dirichlet
        ll += dirichlet_log_prior(
            &[pi_1 / pi_mix_norm, pi_2 / pi_mix_norm, pi_3 / pi_mix_norm],
            alpha_dirichlet,
        );

        // hyper-prior on alpha to allow the model to determine whether to allow mixed distributions
        ll += gamma_log_prior(alpha_dirichlet, 1_f64, 4_f64);

        for (ks, w) in self.ks.iter().zip(self.w_rc.iter()) {
            let ll_exp = ln_pi_exp + (alpha * *ks - log_exp_int);
            let ll_comp1 = ln_pi_1 + log_normalised_gaussian_s2(*ks, mu_1, var_1);
            let ll_comp2 = ln_pi_2 + log_normalised_gaussian_s2(*ks, mu_2, var_2);
            let ll_comp3 = ln_pi_3 + log_normalised_gaussian_s2(*ks, mu_3, var_3);

            let ll_mix = log_sum_exp_slice(&[ll_exp, ll_comp1, ll_comp2, ll_comp3]);

            ll += w * ll_mix
        }

        Ok(ll)
    }
}
