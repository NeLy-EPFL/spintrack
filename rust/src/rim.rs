//! The robust circle fit behind the rim look (`spintrack.detect.RimLook`).
//!
//! The look fits a circle to a few hundred rim points on every frame; this loop runs up
//! to eight rounds per fit, which in numpy is all call overhead.

use crate::geom::solve_spd3;

pub struct CircleFit {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    /// Tukey weight of each point in the last round.
    pub weights: Vec<f64>,
    /// Radial residual `|p - c| - r` of each point in the last round.
    pub residuals: Vec<f64>,
}

/// Weighted algebraic (Kasa) circle fit: `x^2 + y^2 = 2 a x + 2 b y + c` with each
/// row scaled by its weight, as `spintrack.detect.fit_circle` does. The points are
/// centered first, which the fit is invariant to, so the normal equations stay well
/// conditioned. None for a degenerate fit.
fn kasa(x: &[f64], y: &[f64], w: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut m = [[0.0f64; 3]; 3];
    let mut v = [0.0f64; 3];
    for i in 0..x.len() {
        let (u, t) = (x[i] - mx, y[i] - my);
        let w2 = w[i] * w[i];
        let row = [2.0 * u, 2.0 * t, 1.0];
        let rhs = u * u + t * t;
        for j in 0..3 {
            v[j] += w2 * row[j] * rhs;
            for k in j..3 {
                m[j][k] += w2 * row[j] * row[k];
            }
        }
    }
    for j in 0..3 {
        for k in 0..j {
            m[j][k] = m[k][j];
        }
    }
    let s = solve_spd3(&m, v, 0.0)?;
    let r2 = s[2] + s[0] * s[0] + s[1] * s[1];
    if !r2.is_finite() || r2 <= 0.0 {
        return None;
    }
    Some((s[0] + mx, s[1] + my, r2.sqrt()))
}

/// Tukey-weighted circle fit with a fixed outlier cut, the radius held unless
/// `free_radius`; see `spintrack.detect._fit_fixed_cut`. None when a free-radius round
/// is degenerate.
#[allow(clippy::too_many_arguments)]
pub fn fit_fixed_cut(
    x: &[f64],
    y: &[f64],
    (mut cx, mut cy): (f64, f64),
    mut r: f64,
    cut: f64,
    band: f64,
    free_radius: bool,
    rounds: u32,
) -> Option<CircleFit> {
    let n = x.len();
    let mut weights = vec![1.0f64; n];
    let mut residuals = vec![0.0f64; n];
    let mut unit = vec![(0.0f64, 0.0f64); n];
    for k in 0..rounds {
        let cuts = cut.max(if band > 0.0 {
            2.0 * band / 2f64.powi(k as i32)
        } else {
            0.0
        });
        let mut total = 0.0;
        for i in 0..n {
            let (dx, dy) = (x[i] - cx, y[i] - cy);
            let dist = dx.hypot(dy);
            let d = dist - r;
            let t = (d / cuts).clamp(-1.0, 1.0);
            let w = (1.0 - t * t) * (1.0 - t * t);
            residuals[i] = d;
            weights[i] = w;
            total += w;
            let s = dist.max(1e-9);
            unit[i] = (dx / s, dy / s);
        }
        if total <= 0.0 {
            break;
        }
        let (bx, by) = (cx, cy);
        if free_radius {
            (cx, cy, r) = kasa(x, y, &weights)?;
        } else {
            let (mut sx, mut sy) = (0.0, 0.0);
            for i in 0..n {
                sx += weights[i] * (x[i] - r * unit[i].0);
                sy += weights[i] * (y[i] - r * unit[i].1);
            }
            (cx, cy) = (sx / total, sy / total);
        }
        if cuts == cut && (cx - bx).hypot(cy - by) < 1e-6 {
            break;
        }
    }
    Some(CircleFit {
        cx,
        cy,
        r,
        weights,
        residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(cx: f64, cy: f64, r: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
        (0..n)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                // A small deterministic wobble, so the fit has residuals to weigh.
                let rr = r + 0.3 * (7.0 * a).sin();
                (cx + rr * a.cos(), cy + rr * a.sin())
            })
            .unzip()
    }

    #[test]
    fn fixed_radius_recovers_the_center_past_outliers() {
        let (mut x, mut y) = ring(780.0, 767.0, 520.0, 300);
        // The animal: a run of points well outside the rim.
        for i in 0..30 {
            x[i] += 15.0 * (2.0 * std::f64::consts::PI * i as f64 / 300.0).cos();
            y[i] += 15.0 * (2.0 * std::f64::consts::PI * i as f64 / 300.0).sin();
        }
        let fit = fit_fixed_cut(&x, &y, (786.0, 760.0), 520.0, 5.2, 26.0, false, 8).unwrap();
        // The wobble left on the inliers is not zero-mean, hence 0.1 px.
        assert!((fit.cx - 780.0).abs() < 0.1 && (fit.cy - 767.0).abs() < 0.1);
        assert!(fit.weights[..30].iter().all(|&w| w == 0.0));
    }

    #[test]
    fn free_radius_recovers_the_radius() {
        let (x, y) = ring(-40.0, 25.0, 130.0, 200);
        let fit = fit_fixed_cut(&x, &y, (-38.0, 24.0), 128.0, 2.0, 0.0, true, 8).unwrap();
        assert!((fit.r - 130.0).abs() < 0.05);
        assert!((fit.cx + 40.0).abs() < 0.05 && (fit.cy - 25.0).abs() < 0.05);
    }

    #[test]
    fn free_radius_refuses_collinear_points() {
        let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let y = vec![3.0; 20];
        assert!(fit_fixed_cut(&x, &y, (0.0, 0.0), 10.0, 2.0, 0.0, true, 8).is_none());
    }
}
