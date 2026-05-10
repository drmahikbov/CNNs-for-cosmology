---
layout: section
---

# 3.0 Part III

## Simulation-Based Inference

From ABC to conditional normalizing flows

<!--
Speaker: Open Part III. This block is the pedagogical spine of the assignment:
we increase statistical complexity by relaxing assumptions on summaries and
likelihoods—from ABC to Gaussian summaries, mixtures, learned summaries, and
finally flows. Give the audience ~20 seconds to read the subtitle; then say
that MDN algebra, CNN heads, and flow training details are folded into this
single narrative chapter before the main-deck Recap.
-->

---


# 3.0 The Bayesian objective

<div class="grid grid-cols-2 gap-10 items-start">

<div>

**Parameters** (cosmology example)

$$
\theta = (\Omega_M,\,\sigma_8) \in \mathbb{R}^2.
$$

**Forward model**

$$
x \sim p(x \mid \theta),
$$

a (stochastic) simulator for a convergence map $x$ (or a vectorised field).

</div>

<div>

**Goal**

$$
p(\theta \mid x_{\mathrm{obs}}) \;\propto\; p(x_{\mathrm{obs}} \mid \theta)\,p(\theta).
$$

The simulator is a **black box**: we can **sample** $x \mid \theta$, but we **cannot** evaluate $p(x\mid\theta)$ or its gradient in closed form.

</div>

</div>

<div class="mt-10 text-center text-lg font-medium opacity-90">

One equation — **Bayes' rule** — and one obstacle: the **likelihood**.

</div>

<!--
Speaker: Emphasise the asymmetry: sampling is easy, evaluating the density is
hard. Mention that the assignment uses a uniform prior on a rectangle so the
posterior shape is driven almost entirely by the likelihood in summary space.
Do not derive evidence; only note that normalisation drops out for contour
plots of the unnormalised posterior.
-->

---


# 3.0 Approximate Bayesian Computation

<div class="flex flex-col gap-5 text-sm leading-snug max-w-4xl">

<div>

1. Sample $\theta \sim p(\theta)$.
2. Simulate $x \sim p(x\mid\theta)$.
3. Compress $s = S(x) \in \mathbb{R}^m$.
4. **Accept** iff $\|s - s_{\mathrm{obs}}\| < \varepsilon$.

<div class="mt-3 opacity-80 text-xs">

Hard boundary in summary space; no closed-form $p(x\mid\theta)$.

</div>

</div>

<div>

Replace the indicator by a **smooth kernel** on $\mathbb{R}^m$, e.g.

$$
\exp\!\left(-\tfrac{1}{2}(s_{\mathrm{obs}}-\mu(\theta))^\top \Sigma^{-1}(s_{\mathrm{obs}}-\mu(\theta))\right)
$$

<div class="mt-3 text-sm font-medium opacity-90">

</div>

</div>

</div>

<!--
Speaker: Rejection ABC steps, then Gaussian-kernel bridge to §3.2 μ̂ and Σ̂ on the grid.
-->

---


# §3.2 Gaussian summary

<div class="text-sm !leading-snug">

<div class="mb-2 p-2 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 text-center">

<div class="text-xs font-semibold uppercase tracking-wide opacity-70 mb-1">

Pipeline — map $\to$ synthetic likelihood $\to$ posterior on the grid

</div>

$$
x \;\to\; s(x)\in\mathbb{R}^{9} \;\to\; \mathcal{N}\!\bigl(s_{\mathrm{obs}};\,\hat{\mu}(\theta),\,\hat{\Sigma}\bigr) \;\to\; p(\theta\mid s_{\mathrm{obs}})
$$

</div>

<div class="grid grid-cols-2 gap-x-4 gap-y-1 items-start">

<div>

<div class="font-semibold text-sm mb-0.5">MC mean per grid $\theta$</div>

$$
\hat{\mu}(\theta) \;=\; \frac{1}{N}\sum_{n=1}^{N} s\!\left(x^{(n)}\right),
\quad x^{(n)} \sim p(x\mid\theta)
$$

</div>

<div>

<div class="font-semibold text-sm mb-0.5">Fiducial covariance</div>

$$
\hat{\Sigma} \;=\; \mathrm{Cov}\bigl(s(x)\bigm|\theta_{\mathrm{fid}}\bigr),
\quad \theta_{\mathrm{fid}} = (0.25,\,0.84)
$$

<p class="text-xs opacity-90 my-0 mb-0.5 leading-tight">$s_i = S(x_i)$, $\;\bar{s}=\frac{1}{N}\sum_i s_i$:</p>

$$
\hat{\Sigma}_{\mathrm{fid}}=\frac{1}{N-1} \sum_{i=1}^N\left(s_i-\bar{s}\right)\left(s_i-\bar{s}\right)^\top,
\quad x_i \sim p\left(x \mid \theta_{\mathrm{fid}}\right).
$$

<div class="mt-1 p-2 rounded border border-dashed border-slate-300 bg-slate-50 text-slate-500 opacity-80 text-xs leading-tight">

<div class="font-semibold uppercase tracking-wide opacity-90 mb-0.5">Optional — total covariance</div>

$$\operatorname{Cov}(s)=\mathbb{E}_\theta\bigl(\operatorname{Cov}(s \mid \theta)\bigr)+\operatorname{Cov}_\theta(\mu(\theta))$$

Second term: variability of $\mu(\theta)$ across $\theta$ — **pooled** vs noise at **one** $\theta_{\mathrm{fid}}$.

</div>

</div>

</div>

</div>

---

# 3.1–3.2 Result — the cosmic banana

Successful hand-crafted $s(x)$ + Gaussian $s\mid\theta$ $\Rightarrow$ **closed, curved** credible regions in $(\Omega_M,\sigma_8)$.

<div class="grid grid-cols-2 gap-3 mt-4 text-sm">

<div class="p-3 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 leading-snug">
<div class="text-xs font-medium uppercase tracking-wide opacity-70 mb-1.5">§3.2 — approximate posterior</div>
$$
x \;\to\; s(x)\in\mathbb{R}^{9} \;\to\; \text{Gaussian } p(s\mid\theta) \;\to\; p(\theta\mid s_{\mathrm{obs}})
$$
</div>

<div class="p-3 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 leading-snug">
<div class="text-xs font-medium uppercase tracking-wide opacity-70 mb-1.5">§3.1 — reference (true)</div>
$$
x \;\to\; s(x)\in\mathbb{R}^{9} \;\to\; \text{Gaussian } p(s\mid\theta) \;\to\; p_{\mathrm{true}}(\theta\mid s_{\mathrm{obs}})
$$
</div>

</div>

$$
\sigma_8\,\Omega_M^{\alpha/2} \approx \text{constant}, \qquad \alpha \sim 0.5\text{-}0.7.
$$

<div class="grid grid-cols-2 gap-4 mt-4 items-start" style="max-height: 340px">

<div class="flex flex-col gap-1">
<img src="../images/3.2-summary-posterior-2d.png" alt="§3.2 Gaussian summary posterior: contours in (ΩM, σ8)" class="w-full rounded border border-slate-200 object-contain" style="max-height: 300px" />
<span class="text-xs opacity-80">§3.2 — contours (notebook output)</span>
</div>

<div class="flex flex-col gap-1">
<img src="../images/3.1-true-posterior-2d.png" alt="§3.1 true posterior: contours in (ΩM, σ8)" class="w-full rounded border border-slate-200 object-contain" style="max-height: 300px" />
<span class="text-xs opacity-80">§3.1 — true posterior (contours)</span>
</div>

</div>

<div class="mt-6 text-center text-lg font-medium opacity-90">

**Takeaway:** a **good** summary makes a **simple** likelihood model look sophisticated in $\theta$-space.

</div>

<!--
Speaker: Posterior shape follows the usual weak-lensing Ω_m–σ_8 trade-off; the
power-law line is a literature shorthand for the ridge direction, not the
contour equation. Contrast the two pipeline boxes: same s(x) and Gaussian
modeling step; §3.1 uses the reference p_true, §3.2 the approximate p(θ|s).
-->

---


# 3.3 Beyond a single Gaussian

**Mixture in summary space**

<div class="mt-6 p-4 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 text-sm leading-snug">

<div class="text-xs font-medium uppercase tracking-wide opacity-70 mb-2">Pipeline (mixture in summary space)</div>

$$
x \;\to\; s(x)\in\mathbb{R}^{9} \;\to\; \{w_\psi,\mu_\psi,\Sigma_\psi,\ldots\} \;\to\; \sum_{k=1}^{K} w_k(\theta)\,\mathcal{N}\!\bigl(s;\,\mu_k(\theta),\,\Sigma_k(\theta)\bigr) \;\to\; p(\theta\mid s_{\mathrm{obs}})
$$

<div class="mt-3 text-xs opacity-90">


</div>

</div>

$$
p(s \mid \theta) \;=\; \sum_{k=1}^{K} w_k(\theta)\,
\mathcal{N}\!\bigl(s;\,\mu_k(\theta),\,\Sigma_k(\theta)\bigr),
\qquad w_k \ge 0,\ \sum_k w_k = 1.
$$

Higher **expressivity** but higher **variance** and optimisation burden




**Training objective** — simulate pairs, then minimise the negative log-likelihood:

$$
\theta_i \sim p(\theta), \quad x_i \sim p(x \mid \theta_i), \quad s_i = s(x_i)
$$

$$
\mathcal{L}(\psi) \;=\; -\sum_{i=1}^{N} \log q_\psi(s_i \mid \theta_i)
$$

<!--
Speaker: “In Part 3.2 we estimated the mean and covariance directly by Monte Carlo at each cosmology. Here we replace that manual estimation by a neural network that predicts the parameters of a Gaussian mixture as smooth functions of θ. The network is trained on simulated parameter-summary pairs by maximizing the likelihood of the summaries under the predicted mixture. If we choose only one Gaussian component, this should recover essentially the same model as before, but learned parametrically rather than estimated independently at each grid point.”
-->

---

# 3.3 Figures — DeepGM posteriors

<div class="text-sm">

<div class="grid grid-cols-2 gap-4 items-start">

<div class="flex flex-col gap-1.5 min-w-0">

<div class="p-1.5 rounded-md bg-slate-100 border border-slate-200 text-slate-800 leading-tight">

<div class="text-xs font-semibold uppercase tracking-wide opacity-75 mb-0.5">Pipeline A</div>

<div class="text-xs">DeepGM with mixture order K = 1</div>

$$
\begin{gathered}
x \;\to\; s(x)\in\mathbb{R}^9 \;\to\; \psi(\theta)\colon \sum_{k=1}^{K} w_k(\theta)\,\mathcal{N}\!\bigl(s;\,\mu_k(\theta),\,\Sigma_k(\theta)\bigr) \\
\;\to\; p(\theta\mid s_{\mathrm{obs}})\ \text{(grid)}
\end{gathered}
$$

<!-- <p class="text-xs opacity-90 mt-1 leading-tight">Default §3.3 cell: optimisation budget $10^4$ steps.</p> -->

</div>

<img src="../images/3.3-GMM-posterior.png" alt="§3.3 DeepGM posterior, default training length" class="w-full rounded border border-slate-200 object-contain" style="max-height: min(52vh, 440px); min-height: 280px" />

<span class="text-xs opacity-75 leading-tight">Figure file 3.3-GMM-posterior.png — $K=1$, $10^4$ steps.</span>

</div>

<div class="flex flex-col gap-1.5 min-w-0">

<div class="p-1.5 rounded-md bg-slate-100 border border-slate-200 text-slate-800 leading-tight">

<div class="text-xs font-semibold uppercase tracking-wide opacity-75 mb-0.5">Pipeline B</div>

<div class="text-xs">Same s but K = 100 - longer optimisation.</div>

$$
\begin{gathered}
x \;\to\; s(x)\in\mathbb{R}^9 \;\to\; \psi(\theta)\colon \sum_{k=1}^{K} w_k(\theta)\,\mathcal{N}\!\bigl(s;\,\mu_k(\theta),\,\Sigma_k(\theta)\bigr) \\
\;\to\; p(\theta\mid s_{\mathrm{obs}})\ \text{(grid)}
\end{gathered}
$$

<!-- <p class="text-xs opacity-90 mt-1 leading-tight">Optimisation budget $10^5$ steps; export filename contains 100K. Adjust the caption if your export differs.</p> -->

</div>

<img src="../images/3.3GMM-posterior-100K.png" alt="§3.3 DeepGM posterior after longer training" class="w-full rounded border border-slate-200 object-contain" style="max-height: min(52vh, 440px); min-height: 280px" />

<!-- <span class="text-xs opacity-75 leading-tight">Figure file 3.3GMM-posterior-100K.png — $K=100$, $10^5$ steps.</span> -->

</div>

</div>

</div>

<!--
Speaker: 

The Gaussian mixture model enlarges the function class used to approximate p(s∣θ). Because the single-Gaussian synthetic likelihood already provides an excellent approximation, the optimal solution lies near a degenerate configuration where one component carries almost all the weight. In practice, the network must discover this collapse through a much harder optimization problem, and the additional degrees of freedom increase estimation variance without providing meaningful gains in expressivity.


More expressive models are not always better. When the underlying structure is already captured by a simple probabilistic model, additional flexibility can worsen performance by increasing optimization difficulty and statistical variance.
-->


---

# 4.0 Part IV

## Learning summaries with CNNs

From handcrafted statistics to learned representations

<!--
Speaker:
In the previous part, the handcrafted nine-dimensional summary worked surprisingly well. The natural next question is whether we can replace human-designed summaries by a learned summary. In this part, we train a CNN on the maps, extract a latent representation, and then reuse the same Gaussian-summary inference machinery. The important result is not simply that the CNN works or fails; it is what the failure teaches us about regression, information loss, and posterior geometry.
-->

---

# 4.1 From handcrafted summaries to learned summaries

<div class="grid grid-cols-2 gap-8 items-start">

<div>

## Before

Handcrafted summary:

$$
x \;\longrightarrow\; s(x)\in\mathbb{R}^9.
$$

Then synthetic likelihood:

$$
s\mid\theta \approx \mathcal{N}(\mu(\theta),\Sigma).
$$

</div>

<div>

## Now

CNN-learned summary:

$$
x \;\longrightarrow\; z_\psi(x)\in\mathbb{R}^m.
$$

Then reuse the same idea:

$$
z\mid\theta \approx \mathcal{N}(\mu_z(\theta),\Sigma_z).
$$

</div>

</div>

<div class="mt-10 text-center text-lg font-medium opacity-90">

The statistical pipeline is unchanged; only the summary statistic is now learned.

</div>

<!--
Speaker:
The important point is that we are not changing the inference method yet. We are only changing the representation of the map. In Part 3, the summary was handcrafted: band powers, moments, and scale-dependent statistics. Here, the summary is produced by a CNN. Once the CNN has produced a vector z, we treat it exactly like the handcrafted summary: we estimate its mean as a function of theta, estimate a covariance matrix, and build a Gaussian synthetic likelihood. So the experiment isolates one question: can the CNN learn a summary that preserves the same information as the handcrafted one?
-->

---

# 4.1 The tempting choice: \(m=2\)

Since

$$
\theta=(\Omega_M,\sigma_8)\in\mathbb{R}^2,
$$

one might try

$$
z_\psi(x)\in\mathbb{R}^2.
$$

<div class="mt-6 p-4 rounded-lg bg-slate-100 border border-slate-200 text-slate-700">

This is tempting but dangerous:

$$
\dim(\theta)=2
\quad\not\Rightarrow\quad
\dim(\text{sufficient summary})=2.
$$

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

A summary must preserve posterior information, not merely have the same dimension as the parameter.

</div>

<!--
Speaker:
At first sight, using a two-dimensional latent vector looks natural. We have two unknown parameters, Omega_M and sigma_8, so we might hope that two learned numbers are enough. But this is a trap. The dimension of the parameter vector does not determine the dimension of a sufficient statistic. A sufficient statistic must preserve all the information needed for the posterior. Even for two parameters, the data may contain several independent clues about those parameters: power at different scales, non-Gaussianity, tails, peaks, and correlations. Compressing everything into two numbers can therefore destroy information that is needed to close the posterior contour.
-->

---

# 4.2 How the CNN is trained

<div class="grid grid-cols-2 gap-8 items-start">

<div>

## Simple \(m=2\) version

The CNN directly outputs a two-dimensional prediction:

$$
x \;\to\; z_\psi(x)\in\mathbb{R}^2.
$$

Training loss:

$$
\mathcal{L}_{\mathrm{MSE}}
=
\frac1N\sum_i
\|z_\psi(x_i)-\theta_i\|^2.
$$

</div>

<div>

## Larger \(m\) version

Use an explicit latent representation:

$$
x\to z_\psi(x)\in\mathbb{R}^m
\to \hat\theta_\psi(x)\in\mathbb{R}^2.
$$

Training loss:

$$
\mathcal{L}_{\mathrm{MSE}}
=
\frac1N\sum_i
\|\hat\theta_\psi(x_i)-\theta_i\|^2.
$$

</div>

</div>

<div class="mt-6 p-3 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 text-sm">

For \(m>2\), the MSE is applied to the regression head \(\hat\theta_\psi\), not directly to \(z_\psi\).

</div>

<!--
Speaker:
There are two versions in the notebook, and this is where the code can be confusing. In the simplest m equals 2 case, the CNN output itself is compared directly to theta. That only works because both have dimension two. But if we want a larger latent summary, say m equals 9 or 16, we cannot compare z directly to theta anymore. Instead, the network first produces a latent vector z, and then a small regression head maps z to a two-dimensional prediction theta-hat. The MSE is applied only to theta-hat. After training, the latent vector z is what we keep as the learned summary.
-->

---

# 4.2 Why MSE is not posterior inference

The MSE objective learns a point prediction:

$$
x \mapsto \hat\theta_\psi(x).
$$

Under squared loss, the ideal predictor is

$$
\hat\theta_\psi(x)
\approx
\mathbb{E}[\theta\mid x].
$$

<div class="mt-6 p-4 rounded-lg bg-amber-50 border border-amber-200 text-amber-900">

But the posterior is not a point:

$$
p(\theta\mid x)
$$

contains uncertainty, degeneracy, curvature, and possible multimodality.

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

Low MSE can coexist with a badly calibrated posterior.

</div>

<!--
Speaker:
This is the conceptual mistake that Part 4 exposes. Mean squared error trains the network to predict one best parameter value. In the ideal limit, that best point is the conditional mean of theta given the map. But Bayesian inference is not asking only for one best point. It asks for a full distribution over plausible theta values. If the true posterior is elongated or banana-shaped, its mean is only a crude summary. Therefore, a representation trained for low MSE may be good for point prediction and still bad for uncertainty quantification.
-->

---

# 4.3 Reconstructing a posterior after CNN training

After training the CNN, we discard the regression head and use

$$
z_{\mathrm{obs}} = z_\psi(x_{\mathrm{obs}})
$$

as the observed summary.

For each grid point \(\theta\):

$$
\hat\mu_z(\theta)
=
\frac1N
\sum_{n=1}^N
z_\psi(x^{(n)}),
\qquad
x^{(n)}\sim p(x\mid\theta).
$$

At the fiducial cosmology:

$$
\hat\Sigma_z
=
\operatorname{Cov}\!\left(z_\psi(x)\mid\theta_{\mathrm{fid}}\right).
$$

Then:

$$
p(\theta\mid z_{\mathrm{obs}})
\propto
p(\theta)\,
\mathcal{N}\!\left(z_{\mathrm{obs}};\hat\mu_z(\theta),\hat\Sigma_z\right).
$$

<!--
Speaker:
Once the CNN is trained, the inference step is exactly the same as in the handcrafted-summary case. For every candidate theta on the grid, we simulate maps, pass them through the CNN, and average their latent summaries. This gives us the Monte Carlo estimate of the mean latent summary at that theta. Separately, we estimate the covariance of z at the fiducial cosmology. Finally, we evaluate a Gaussian likelihood for the observed latent vector. So the CNN does not directly give the posterior here. It gives a summary, and we build a Gaussian likelihood on top of that summary.
-->

---

# 4.3 Result: the cosmic freeway

With \(m=2\), the posterior becomes an open ridge instead of a closed banana.

<div class="grid grid-cols-2 gap-6 mt-4 items-start">

<div class="flex flex-col gap-2">
<img src="../images/cosmic-freeway.png" class="w-full rounded border border-slate-200 object-contain" style="max-height: 330px" />
<span class="text-xs opacity-70 text-center">CNN \(z_\psi(x)\in\mathbb{R}^2\) + Gaussian likelihood in \(z\)</span>
</div>

<div class="flex flex-col gap-2">
<img src="../images/cosmic-freeway-comparison.png" class="w-full rounded border border-slate-200 object-contain" style="max-height: 330px" />
<span class="text-xs opacity-70 text-center">Handcrafted banana vs CNN freeway</span>
</div>

</div>

<div class="mt-4 text-center text-lg font-medium opacity-90">

The CNN has learned some information, but not enough to close the degeneracy.

</div>

<!--
Speaker:
This is the key empirical observation. The posterior is not completely wrong: it has the right broad degeneracy direction. But it fails to close into the banana obtained with handcrafted summaries. I call this the cosmic freeway: the posterior mass forms a long open road through parameter space. This does not necessarily mean the CNN has high regression error. It means that the latent summary, together with the Gaussian likelihood placed on it, has lost information along one direction of the cosmological degeneracy.
-->

---

# 4.4 What went wrong?

There are three distinct failure modes.

<div class="grid grid-cols-3 gap-4 mt-6 text-sm">

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## 1. Bottleneck

\(z\in\mathbb{R}^2\) may not contain enough independent statistics.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## 2. Objective mismatch

MSE trains point prediction, not posterior geometry.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## 3. Latent likelihood mismatch

The Gaussian model may be appropriate for the handcrafted summary \(s(x)\), but not for the learned CNN representation \(z_\psi(x)\).

</div>

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

The freeway is not “just a bad CNN”; it is a mismatch between representation, loss, and likelihood model.

</div>

<!--
Speaker:
There is no single magic explanation. The failure comes from the interaction of three choices. First, the latent dimension may be too small. Second, the training objective is MSE, which optimizes a point estimator. Third, the same Gaussian likelihood recipe that works for \(s(x)\) may be wrong for \(z_\psi(x)\). If any of these choices is poorly aligned with the inference problem, the posterior can open into a ridge. This is why Part 4 is statistically interesting: it shows that learning a representation is not enough. The representation must be trained and used in a way that preserves posterior information.
-->

---

# 4.5 Fisher information: local sensitivity to parameters

The score is

$$
u_\theta(x)
=
\nabla_\theta \log p(x\mid\theta).
$$

The Fisher information is

$$
\mathcal{I}_x(\theta)
=
\mathbb{E}_{x\mid\theta}
\left[
u_\theta(x)u_\theta(x)^\top
\right].
$$

<div class="mt-6 p-4 rounded-lg bg-slate-100 border border-slate-200 text-slate-700">

Large eigenvalue: moving in that parameter direction strongly changes the data distribution.

Small eigenvalue: moving in that direction barely changes the data distribution.

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

A degeneracy is a small Fisher eigenvalue.

</div>

<!--
Speaker:
Fisher information measures local distinguishability. Imagine moving theta slightly in some direction. If the distribution of maps changes a lot, that direction has high Fisher information and the parameter is well constrained. If the distribution barely changes, that direction has low Fisher information and the posterior is elongated. In our two-parameter problem, the banana or freeway is essentially a visual expression of anisotropic Fisher information: one direction is much better constrained than the other.
-->

---

# 4.5 Compression cannot create information

The inference chain is

$$
\theta \longrightarrow x \longrightarrow z_\psi(x).
$$

A deterministic summary cannot increase information:

$$
\mathcal{I}_{z}(\theta)
\preceq
\mathcal{I}_{x}(\theta).
$$

<div class="mt-6 p-4 rounded-lg bg-amber-50 border border-amber-200 text-amber-900">

If \(z_\psi(x)\) discards information along the weak direction, no downstream likelihood model can recover it.

</div>

<!--
Speaker:
The CNN summary is a deterministic compression of the original map. Once information is thrown away by that compression, the later Gaussian likelihood cannot reconstruct it. This is the information-theoretic reason why m equals 2 can fail. The original map may contain enough information to close the banana, but the two-dimensional learned summary may preserve mostly the dominant combination of parameters and discard weaker clues that distinguish Omega_M from sigma_8.
-->

---

# 4.6 Latent geometry: where the posterior comes from

Assume the Gaussian summary model

$$
z\mid\theta
\sim
\mathcal{N}(\mu_z(\theta),\Sigma_z).
$$

The posterior is determined by three objects:

<div class="grid grid-cols-3 gap-4 mt-6 text-sm">

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## \(\mu_z(\theta)\)

Where each cosmology lives in latent space.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## \(\Sigma_z\)

Which latent directions are noisy or informative.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## \(z_{\mathrm{obs}}\)

The observed map after CNN compression.

</div>

</div>

$$
\log p(z_{\mathrm{obs}}\mid\theta)
=
-\frac12
(z_{\mathrm{obs}}-\mu_z(\theta))^\top
\Sigma_z^{-1}
(z_{\mathrm{obs}}-\mu_z(\theta))
+\mathrm{const}.
$$

<!--
Speaker:
This is the cleanest way to understand the geometry. For every theta, the simulator plus CNN produces a cloud of latent points. The center of that cloud is mu_z(theta). The covariance Sigma_z tells us the shape of the cloud. The observed map gives one latent point z_obs. The likelihood of a parameter value is high when its cloud center is close to z_obs in Mahalanobis distance. Therefore the posterior in theta-space is obtained by pulling back distances from latent space to parameter space.
-->

---

# 4.6 Local Jacobian and induced metric

A small parameter displacement changes the latent mean by

$$
\mathrm{d}\mu_z
=
J_\mu(\theta)\,\mathrm{d}\theta,
\qquad
J_\mu(\theta)
=
\frac{\partial \mu_z}{\partial \theta^\top}
\in\mathbb{R}^{m\times2}.
$$

Substituting into the Gaussian distance gives

$$
\boxed{
\mathcal{I}_{\mathrm{approx}}(\theta)
=
J_\mu(\theta)^\top
\Sigma_z^{-1}
J_\mu(\theta)
}
$$

<div class="mt-6 text-sm opacity-85">

This is the Fisher information induced by the Gaussian model in latent space.

</div>

<!--
Speaker:
This equation is the mathematical core of the explanation. The Jacobian tells us how the expected latent summary moves when we change Omega_M or sigma_8. The covariance inverse tells us how expensive a movement is in latent space. Multiplying them gives a two-by-two matrix in parameter space. If this matrix has one very small eigenvalue, then one direction in theta barely changes the latent distribution, and the posterior becomes a long ridge. That is the freeway.
-->

---

# 4.7 Why increasing \(m\) can help

For \(z_\psi(x)\in\mathbb{R}^m\),

$$
J_\mu(\theta)\in\mathbb{R}^{m\times2}.
$$

Increasing \(m\) gives the summary more channels through which to encode parameter-dependent structure.

<div class="mt-6 p-4 rounded-lg bg-slate-100 border border-slate-200 text-slate-700">

More rows in \(J_\mu\) can improve the conditioning of

$$
J_\mu^\top\Sigma_z^{-1}J_\mu.
$$

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

The goal is not more dimensions for their own sake, but more independent information about \(\theta\).

</div>

<!--
Speaker:
Increasing the latent dimension is not a cosmetic change. In the induced Fisher matrix, the Jacobian has m rows and two columns. With m equals 2, there are only two latent coordinates through which the network can express all parameter sensitivity. With m larger than 2, the CNN can encode several different features of the map: power at different scales, non-Gaussianity, morphology, and so on. If these features respond differently to Omega_M and sigma_8, they improve the conditioning of the information matrix and can help close the posterior.
-->

---

# 4.7 The cost of larger \(m\)

Larger latent summaries are not free.

<div class="grid grid-cols-3 gap-4 mt-6 text-sm">

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## Covariance size

\[
\Sigma_z\in\mathbb{R}^{m\times m}
\]

has \(m(m+1)/2\) entries.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## Simulation cost

Estimating \(\mu_z(\theta)\) and \(\Sigma_z\) needs more Monte Carlo samples.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## Density modelling

A higher-dimensional \(z\) makes \(p(z\mid\theta)\) harder to fit.

</div>

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

There is a trade-off between information preservation and statistical stability.

</div>

<!--
Speaker:
The obvious reaction is to make m very large. But this has a cost. The covariance matrix grows quadratically with m. The Monte Carlo estimates become noisier unless we increase the simulation budget. And if we later train a neural likelihood on z, the density estimation problem becomes harder. This is exactly the trade-off in summary design: compress too much and lose information; compress too little and the inference model becomes unstable.
-->

---

# 4.8 Neural likelihood estimation on \(z\)

<div class="mb-2 p-2 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 text-sm leading-snug">

<div class="text-xs font-semibold uppercase tracking-wide opacity-70 mb-1.5 text-center">

Notebook / cosmo_map_inference — NLE sees CNN latents only

</div>

<p class="text-xs text-center leading-tight mb-2">

<span class="font-semibold">train_nle_on_cnn_z</span> samples \(\theta\), draws \(x\sim p(x\mid\theta)\), then \(z=z_\psi(x)\) from the trained CNN (same encoder as cnn summaries / cnn_flow_encoder; typically frozen). <span class="font-semibold">NeuralLikelihoodEstimatorZ</span> takes \(\theta\) as input and outputs a density in \(z\) — the object is \(q_\phi(z\mid\theta)\), not \(q_\phi(x\mid\theta)\) and not \(q_\phi(s\mid\theta)\) unless you deliberately swap the encoder for handcrafted \(s(x)\).

</p>

$$
\theta,\quad x\sim p(x\mid\theta),\quad z=z_\psi(x)=\mathrm{CNN}_\psi(x),\qquad q_\phi(z\mid\theta)
$$

<p class="text-xs opacity-85 text-center mt-1.5 mb-0 leading-tight">

Raw \(x\) never enters the NLE MLP; \(x\) only passes through \(\mathrm{CNN}_\psi\) to produce \(z\).

</p>

</div>

Instead of imposing a fixed Gaussian likelihood,

$$
z\mid\theta
\approx
\mathcal{N}(\mu_z(\theta),\Sigma_z),
$$

we can learn a conditional likelihood model:

$$
q_\phi(z\mid\theta).
$$

Training data:

$$
\theta_i\sim p(\theta),
\qquad
x_i\sim p(x\mid\theta_i),
\qquad
z_i=z_\psi(x_i).
$$

Training objective:

$$
\mathcal{L}(\phi)
=
-\sum_i
\log q_\phi(z_i\mid\theta_i).
$$

<!--
Speaker:
The next remedy is to stop hand-building the Gaussian likelihood in z-space. Instead, we train a neural likelihood estimator. The CNN is used to produce summaries z. Then a second network takes theta as input and predicts a probability density for z. The training objective is the negative log-likelihood of simulated latent summaries. This is still a likelihood-based method: after training, we evaluate q_phi of z_obs given theta on the grid and multiply by the prior.
-->

---

# 4.8 NLE posterior on the grid

<div class="mb-1.5 px-2 py-1 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 text-xs leading-tight text-center">

$$
x \xrightarrow{\;\mathrm{CNN}_\psi\;} z_\psi(x),\qquad q_\phi(z\mid\theta)\ \text{(density on }z\text{, conditioned on }\theta\text{)}
$$

</div>

<div class="text-xs leading-tight mt-1 flex flex-col gap-1">

With trained \(q_\phi(z\mid\theta)\), on the same \(\theta\)-grid as before:

$$
p(\theta\mid z_{\mathrm{obs}}) \propto p(\theta)\,q_\phi(z_{\mathrm{obs}}\mid\theta).
$$

<!-- <div class="px-2 py-1.5 rounded-lg bg-slate-100 border border-slate-200 text-slate-700">

Gaussian-on-\(z\) uses \(\mathcal{N}(z_{\mathrm{obs}};\,\hat\mu_z(\theta),\,\hat\Sigma_z)\); NLE replaces that factor by \(q_\phi(z_{\mathrm{obs}}\mid\theta)\). Same Bayes step — only the likelihood model changes.

</div> -->

<div class="mt-2 flex flex-col gap-0.5 items-center">

<img src="../images/4.2-NLE-posterior.png" alt="NLE posterior on the (ΩM, σ8) grid" class="w-full max-w-3xl rounded border border-slate-200 object-contain mx-auto" style="max-height: min(52vh, 400px)" />

<!-- <span class="text-xs opacity-80 text-center">Posterior from NLE on \(z\) (notebook output)</span> -->

</div>

</div>

<!--
Speaker:
This slide is important because it prevents a common confusion. Neural likelihood estimation does not directly output the posterior. It learns the likelihood of the latent summary given theta. The posterior still comes from Bayes' rule. The practical advantage is that once the neural likelihood is trained, evaluating the likelihood on the theta grid is cheap. We no longer need to simulate many maps at every grid point just to estimate mu_z of theta.
-->

---

# 4.9 What Part IV teaches us

<div class="grid grid-cols-2 gap-8 text-sm">

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## What worked

- The CNN learns parameter-sensitive features.
- The resulting posterior captures part of the degeneracy.
- Higher-dimensional \(z\) and NLE can improve the pipeline.

</div>

<div class="p-4 rounded-lg bg-slate-100 border border-slate-200">

## What failed

- \(m=2\) was too restrictive.
- MSE trained point prediction, not posterior geometry.
- Gaussian-on-\(z\) imposed a rigid likelihood model.

</div>

</div>

<div class="mt-8 text-center text-lg font-medium opacity-90">

Part IV is a warning: learned summaries are useful only if they preserve the information needed for inference.

</div>

<!--
Speaker:
The conclusion of Part 4 is not that CNNs are useless. The conclusion is that representation learning must be aligned with inference. A CNN trained only for point prediction may not preserve the information needed to construct credible regions. A two-dimensional bottleneck can preserve the dominant degeneracy direction but lose the weaker information needed to close the contour. This is why modern SBI methods train representations and density models together, rather than first training a regressor and then hoping that its latent space is sufficient.
-->

---

# 5.0 Part V
## Direct Neural Posterior Estimation

<div class="mt-8 text-slate-500 text-sm">

From approximating the likelihood to directly learning $p(\theta \mid x)$.

</div>

<!--
Speaker: In Parts III–IV we modelled the likelihood in a compressed space z.
Here we go further and train a conditional normalising flow that maps noise
directly to the posterior, amortised over all observations at once.
-->

---


# 5.1 Direct neural posterior estimation

**Conditional normalising flow**

<div class="mb-3 p-3 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 text-sm leading-snug">

$$
x \;\to\; \{\psi,\ldots\} \;\to\; z_\psi(x) \;\to\; \{\phi,\ldots\} \;\to\; q_\phi(\theta\mid z)
$$

</div>

$$
u \sim \mathcal{N}(0,I), \qquad
\theta = f_\phi(u;\,z_\psi(x))
$$

**Density** (change of variables)

$$
q_\phi(\theta \mid z)
= \pi(u)\,\Bigl|\det \frac{\partial f_\phi}{\partial u}(u;z)\Bigr|^{-1},
\quad u = f_\phi^{-1}(\theta;z).
$$

The map $f_\phi$ depends on the latent vector $z_\psi(x)$ as an extra input, so one network defines $q_\phi(\theta\mid z)$ for every $x$ after encoding. When $\dim(x)$ is large, conditioning on $z$ keeps the flow in low dimension.

<!--
Speaker: Amortised posterior: same φ, ψ for all x; z replaces raw pixels in the flow input. Mention invertibility and Jacobian for training.
-->

---


# 5.1 Change of variables for the flow

Let $f_\phi(\cdot; z)$ be a smooth bijection $\mathbb{R}^2 \to \mathbb{R}^2$ with tractable Jacobian determinant, for each fixed $z$.

Then

$$
q_\phi(\theta \mid z)
= \mathcal{N}\!\bigl(u;\,0,I\bigr)\,
\Bigl|\det J_{f_\phi}(u;z)\Bigr|^{-1},
\quad \theta = f_\phi(u;z).
$$

<div class="mt-8 text-center text-lg font-medium opacity-90">

The same $f_\phi$ is used to evaluate $\log q_\phi(\theta\mid z)$ and to generate samples by pushing $u$ forward.

</div>

<!--
Speaker: Invertibility + Jacobian: standard flow building blocks (coupling, autoregressive layers, splines). det J corrects the base density when the map stretches or contracts volume.
-->

---


# 5.2 Why flows are more expressive than MDNs here

<div class="grid grid-cols-2 gap-10">

<div>

**Mixture of Gaussians**

Patches the target with **ellipsoids**; curvature needs many components.

</div>

<div>

**Flow**

Composes **simple** deformations; can warp a single Gaussian into a **thin curved manifold**.

</div>

</div>

<!--
Speaker: MDNs are still excellent baselines in low dimension; flows shine when
the posterior is a thin curved sheet where many ellipses would be wasteful.
Avoid claiming flows always win—sample efficiency and training stability still
matter.
-->

---


# 5.3 Qualitative comparison (assignment narrative)

<div class="grid grid-cols-2 gap-6 text-sm">

<div>

1. **Hand-crafted $s$, Gaussian** — closed banana when $s$ is informative.
2. **CNN $m{=}2$ + Gaussian in $z$** — freeway / open ridge if information is lost.

</div>

<div>

3. **CNN larger $m$ + Gaussian** — can partially **re-close** the posterior.
4. **CNN + conditional flow** — models **$p(\theta\mid z)$** directly, geometry learned.

</div>

</div>

<div class="mt-6 opacity-80 text-sm">

Side-by-side numerical plots live in the notebook (true posterior vs summary vs flow).

</div>

<div class="grid grid-cols-2 gap-4 mt-4 text-xs leading-snug">

<div class="p-2 rounded border border-slate-200">

**Explicit:** $x \to z_\psi \to q_\phi(\theta\mid z)$ — modular $z$ you can audit; preferred when the summary is part of the scientific claim.

</div>

<div class="p-2 rounded border border-slate-200">

**Implicit:** $x \to q_\Phi(\theta\mid x)$ — single map, no bottleneck; harder to interpret.

</div>

</div>

<!--
Speaker: Storyboard slide; judge by geometry and calibration. Explicit vs implicit recap from former main-deck Part IV.
-->

---


# 5.4 Beyond flows (outlook)

<v-clicks>

- **Transformers** as field encoders (context for flows or score models).
- **Neural ratio estimation** $r_\phi(x,\theta) \approx p(x\mid\theta)/p(x\mid\theta_0)$.
- **Score-based** / diffusion samplers targeting $p(\theta\mid x)$ without explicit normalising constants.

</v-clicks>

<!--
Speaker: One line each—breadth not depth. NRE links to ABC acceptance weights;
score/diffusion when densities are intractable but scores are learnable. Take-home
bullets are in the main-deck Recap after this chapter.
-->
