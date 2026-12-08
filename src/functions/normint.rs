//! Normalisational Integral functions
//! 

use anyhow;

use crate::functions::numerical::log_diff_exp;


/// Integral of a exponential function
pub fn ln_norm_int_exponential_ab(alpha: f64, x_min: f64, x_max: f64) -> anyhow::Result<f64> {
    let t1 = -alpha.ln();
    let t2 = log_diff_exp(alpha * x_max, alpha * x_min)?;

    Ok(t1 + t2)
}