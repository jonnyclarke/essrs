//! Helper functions to directly modify log-likelihood to apply prior distributions on given parameters.

use statrs::function::gamma::ln_gamma;

use crate::functions::likelihood::{log_normalised_gaussian, log_normalised_gaussian_s2};

#[cfg_attr(all(doc, feature = "doc-math"), katexit::katexit)]
/// Exponential prior
///
/// $$
/// P(x) = \lambda * e^{-\lambda \cdot x}
/// $$
/// $$
/// \ln\left( P\left(x\right)\right) = \ln(\left(\lambda\right) - \lambda \cdot x
/// $$
/// where lambda controls the scale of the distribution.
///
/// NOTE: this function has no return value. Instead it modifies the passed reference to the log-likelihood.
///
/// # Arguments
/// * `x` - parameter for which prior is to be applied.
/// * `lambda` - the scale of the distribution.
/// * `&mut ll` - reference to mutable log-likelihood vartiable.
pub fn ln_prior_exponential(x: f64, lambda: f64, ll: &mut f64) {
    *ll += lambda.ln() - lambda * x
}

/// Normal distribution prior
pub fn ln_prior_normal(x: f64, mu: f64, sigma: f64, ll: &mut f64) {
    *ll += log_normalised_gaussian(x, mu, sigma)
}

/// Normal distribution prior - known variance
#[inline(always)]
pub fn lnprior_normal_var(x: f64, mu: f64, var: f64, ll: &mut f64) {
    *ll += log_normalised_gaussian_s2(x, mu, var)
}

/// dirichlet
/// TODO
///
pub fn dirichlet_log_prior(weights: &[f64], alpha: f64) -> f64 {
    if alpha <= 0.0 || weights.iter().any(|&w| w <= 0.0) {
        return f64::NEG_INFINITY;
    }

    let n = weights.len() as f64;

    let log_normalisation = ln_gamma(n * alpha) - n * ln_gamma(alpha);

    let log_weights: f64 = weights.iter().map(|w| w.ln()).sum();

    log_normalisation + (alpha - 1.0) * log_weights
}


/// Asymmetric Dirichlet log-prior.
pub fn asymmetric_dirichlet_log_prior(weights: &[f64], alphas: &[f64]) -> f64 {
    if weights.is_empty()
        || weights.len() != alphas.len()
        || weights.iter().any(|&w| w <= 0.0)
        || alphas.iter().any(|&a| a <= 0.0)
    {
        return f64::NEG_INFINITY;
    }

    let alpha_sum: f64 = alphas.iter().sum();

    let log_normalisation =
        ln_gamma(alpha_sum)
        - alphas.iter().map(|&a| ln_gamma(a)).sum::<f64>();

    let log_weights: f64 = weights
        .iter()
        .zip(alphas.iter())
        .map(|(&w, &a)| (a - 1.0) * w.ln())
        .sum();

    log_normalisation + log_weights
}

/// gamma function
/// TODO
#[inline(always)]
pub fn gamma_log_prior(
    alpha: f64,
    shape: f64,
    rate: f64,
) -> f64 {
    if alpha <= 0.0 {
        return f64::NEG_INFINITY;
    }

    shape * rate.ln()
        - ln_gamma(shape)
        + (shape - 1.0) * alpha.ln()
        - rate * alpha
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case(0.0, 1.0, 1.0_f64.ln())]
    #[case(1.0, 1.0, (1.0_f64 * (-1.0_f64).exp()).ln())]
    #[case(1.234, 2.345, (2.345_f64 * (-2.345_f64 * 1.234_f64).exp()).ln())]
    fn test_ln_prior_exponential(#[case] x: f64, #[case] lambda: f64, #[case] target: f64) {
        let mut ll: f64 = 0.0;
        ln_prior_exponential(x, lambda, &mut ll);
        assert_eq!(ll, target);
    }

    #[rstest]
    #[case(
        0.0, 1.0, 2.0,
        -0.5 * 0.5_f64.powi(2) - 0.5 * (2.0 * std::f64::consts::PI * 2.0_f64.powi(2)).ln()
    )]
    fn test_ln_prior_normal(
        #[case] x: f64,
        #[case] mu: f64,
        #[case] sigma: f64,
        #[case] target: f64,
    ) {
        let mut ll: f64 = 0.0;
        ln_prior_normal(x, mu, sigma, &mut ll);
        assert_eq!(ll, target);
    }
}
