---
theme: default
title: Simulation-Based Inference for Cosmological Random Fields
info: |
  ## Simulation-Based Inference for Cosmological Random Fields
  From Gaussian Random Fields to Neural Posterior Estimation.
class: text-center
colorSchema: light
toc: false
fonts:
  sans: Inter
  serif: 'Source Serif Pro'
  mono: 'JetBrains Mono'
mdc: true
transition: fade
highlighter: shiki
lineNumbers: false
favicon: 'data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E%3Ccircle cx=%228%22 cy=%228%22 r=%226%22 fill=%22%2382a8ff%22/%3E%3C/svg%3E'
---

<!--
Speaker: Today I will present the statistical logic behind the assignment. The goal is not to walk through every notebook cell, but to understand why the methods are introduced in this order. We start from Gaussian random fields, where the theory is clean and the power spectrum is sufficient. Then we move toward the realistic situation, where the simulator is a black box, the field is not fully Gaussian, and we need summary statistics or learned representations to perform inference.
-->

# Simulation-Based Inference

# for Cosmological Random Fields

<div class="text-xl opacity-80 mt-6 font-serif italic">
From Gaussian Random Fields to Neural Posterior Estimation
</div>

<div class="abs-bl mx-14 my-12 opacity-70 text-sm">
  <div>Author: <em>your name</em></div>
  <div>Course: <em>Statistical Methods FS 2026 — ETH Zürich</em></div>
  <div>Date: <em>May 2026</em></div>
</div>

<style>
:root {
  --slidev-theme-primary: #1e3a5f;
}
.slidev-layout {
  background:
    radial-gradient(ellipse at 25% 18%, rgba(30, 58, 95, 0.06), transparent 52%),
    radial-gradient(ellipse at 82% 78%, rgba(71, 85, 105, 0.05), transparent 52%),
    linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  color: #0f172a;
}
.slidev-layout h1 { color: #020617; letter-spacing: -0.02em; }
.slidev-layout h2 { color: #1e293b; }
.slidev-layout code { background: rgba(15, 23, 42, 0.06); color: #0f172a; }
.slidev-layout a { color: #1e40af; }
em { color: #334155; }
</style>

---

# Plan of the talk

<div class="grid grid-cols-2 gap-8 text-base mt-6">

<div>

**I. Gaussian random fields**
<br>What they are, why they're cosmologically natural, how to simulate one.

**II. Summary statistics**
<br>Why compress 4096 pixels into ~10 numbers, and what is lost.

**III. Simulation-based inference**
<br>Notebook §3–§5 in one narrative: ABC → summaries → Gaussian / mixture on $s$ → CNN $z_\psi(x)$ → Fisher / geometry → flows and amortised posteriors (MDN algebra and CNN heads folded into this block).

</div>

<div>

**Recap**
<br>Concept map, statistical concepts, outlook — after the imported chapter.

</div>

</div>

<!--
Speaker: The talk has three main parts. First, I introduce Gaussian random fields and explain why Fourier space is the natural language for them. Second, I discuss summary statistics: why we cannot work directly with all 4096 pixels, and why the assignment uses band powers and moments. Third, I explain the simulation-based inference part, where we use summaries to construct approximate likelihoods and then move toward learned summaries and neural posterior methods. The final recap will connect all the statistical concepts.
-->

---
layout: section
---

# Part I

## Gaussian Random Fields

<!--
Speaker: We begin with Gaussian random fields. This is the clean theoretical starting point of the assignment, because in this regime the full distribution is determined by second-order statistics. That is why the power spectrum plays such a central role.
-->

---

# What is a random field?

A **random field** is a collection of random variables indexed by a continuous
position $\mathbf r$ in some domain $\mathcal D \subset \mathbb R^d$:

$$
x : \mathcal D \to \mathbb R, \qquad \mathbf r \mapsto x(\mathbf r), \qquad
x(\mathbf r) \sim \text{some distribution.}
$$

Equivalently: a probability measure on a function space.

<div class="grid grid-cols-2 gap-8 mt-6">

<div>

**Cosmological convergence map** $\kappa(\boldsymbol\theta)$ on a 50° patch of
sky measures projected dark matter along the line of sight. Treated as one
realisation of a random field whose statistics depend on the cosmology
$(\Omega_M, \sigma_8)$.

</div>

<div>

**Discretisation.** We sample on a $64 \times 64$ pixel grid:

$$
x \in \mathbb R^{4096}.
$$

The pixel value $x_{ij}$ is one realisation of $x(\mathbf r_{ij})$ at the
pixel centre.

</div>

</div>

<!--
Speaker: A random field is best thought of as a random function. Instead of having one random variable, we have one random variable at every position in space. In cosmology, the example here is a convergence map, which represents projected matter along the line of sight. Once we discretise the map on a 64 by 64 grid, the field becomes a vector in (\mathbb R^{4096}). So even though the underlying object is conceptually a function, the notebook works with finite-dimensional pixel vectors.
-->

---

# Gaussian random fields

A random field $x$ is **Gaussian** if every finite collection of evaluations is
jointly Gaussian:

$$
\bigl( x(\mathbf r_1), \dots, x(\mathbf r_n) \bigr)
\sim \mathcal N\bigl( \boldsymbol\mu, \boldsymbol\Sigma \bigr),
\qquad \forall n, \forall \mathbf r_1, \dots, \mathbf r_n \in \mathcal D.
$$

A Gaussian random field is therefore *fully described* by two functions:

<div class="grid grid-cols-2 gap-8 mt-6">

<div>

**Mean field**

$$
\mu(\mathbf r) = \mathbb E[x(\mathbf r)].
$$

For convergence maps, $\mu \equiv 0$ after subtracting the average.

</div>

<div>

**Covariance kernel**

$$
C(\mathbf r, \mathbf r') = \mathbb E[\,x(\mathbf r)\,x(\mathbf r')\,].
$$

A symmetric positive-definite function on $\mathcal D \times \mathcal D$.

</div>

</div>

<div class="mt-6 opacity-80 italic text-sm">
Two infinite-dimensional summaries reduce the field to a tractable object.
</div>

<!--
Speaker: A Gaussian random field is defined by the property that any finite collection of field values is jointly Gaussian. This is the field analogue of a multivariate Gaussian random vector. The crucial consequence is that the entire distribution is determined by the mean function and the covariance kernel. In the convergence map setting, we usually subtract the average, so the mean is zero, and the real object of interest is the covariance structure.
-->

---

# Stationarity and Fourier diagonalisation

A field is **homogeneous (stationary)** if its statistics are
translation-invariant:

$$
C(\mathbf r, \mathbf r') = C(\mathbf r - \mathbf r').
$$

It is **isotropic** if they are also rotation-invariant: $C$ depends only on
$\|\mathbf r - \mathbf r'\|$.

<div class="mt-3">

Under stationarity, the Fourier transform diagonalises the covariance: distinct
Fourier modes are *uncorrelated*.

$$
\tilde x(\mathbf k) = \int_{\mathcal D} \mathrm e^{-i\mathbf k\cdot\mathbf r}\,
x(\mathbf r)\,\mathrm d^d r,
\qquad
\bigl\langle \tilde x(\mathbf k)\, \tilde x^{*}(\mathbf k') \bigr\rangle
= (2\pi)^d\,\delta^{(d)}(\mathbf k - \mathbf k')\,P(\mathbf k).
$$

</div>

The **power spectrum** $P(\mathbf k) = \mathbb E[\,|\tilde x(\mathbf k)|^2\,]$
quantifies how much variance the field has at each spatial frequency.

For an isotropic field $P(\mathbf k) = P(\|\mathbf k\|) = P(\ell)$, where in
cosmology we call $\ell$ the *multipole*.

<!--
Speaker: Stationarity means that the covariance only depends on separation, not on absolute position. Once we have translation invariance, Fourier modes diagonalise the covariance. This means that different Fourier modes become uncorrelated. The power spectrum (P(k)) then tells us how much variance the field has at each spatial frequency. In cosmology we usually write this frequency variable as (\ell), the multipole. This is why the assignment generates fields in Fourier space: the covariance becomes simple there.
-->

---

# Power per spatial scale: a visual

<div class="grid grid-cols-2 gap-8 mt-4">

<div>

**Real space**: a texture with mostly long-wavelength structure (smooth, large
blobs).

**Fourier space**: power concentrated at small $\|\mathbf k\|$.

```
Real space:     Fourier space:
░ ▓░ ░░         ●  ·  ·  ·
░ ▓▓▓░▓         ●  ●  ·  ·
░ ░ ░░          ●  ·  ·  ·
   ▓ ░          ·  ·  ·  ·
```

</div>

<div>

**Real space**: a high-contrast texture with fine grain.

**Fourier space**: power extends to large $\|\mathbf k\|$.

```
Real space:     Fourier space:
▓▒▓░▒▓░         ●  ●  ●  ·
░▒░▓░▒▓         ●  ●  ●  ●
▓░▒▓░░▒         ●  ●  ●  ·
▒░▓▒▒▓░         ·  ●  ●  ●
```

</div>

</div>

<div class="mt-6 opacity-80 italic text-sm">
A Gaussian random field with a different $P(\ell)$ produces a visually
different texture. Cosmological parameters $(\Omega_M, \sigma_8)$ enter
only through $P(\ell)$.
</div>

<!--
Speaker: This slide is just the intuition behind the power spectrum. Low frequencies correspond to large smooth structures in real space. High frequencies correspond to small-scale grain or sharp features. So when we modify the power spectrum, we modify the visual texture of the field. In the assignment, the cosmological parameters affect the power spectrum, and the power spectrum controls the random maps we generate.
-->

---

# Generating a Gaussian field — the recipe

```mermaid
flowchart LR
  A["choose θ = (Ω_M, σ_8)"] --> B["evaluate P(ℓ) on the 2D grid"]
  B --> C["draw i.i.d. Gaussian Re(x̃), Im(x̃)"]
  C --> D["scale by √(P(ℓ)/2) per mode"]
  D --> E["enforce Hermitian symmetry"]
  E --> F["inverse FFT → x(r)"]
  F --> G["subtract mean → zero-mean map"]
```

For each Fourier mode on the rfft half-plane,

$$
\mathrm{Re}\,\tilde x(\mathbf l),\ \mathrm{Im}\,\tilde x(\mathbf l) \;\overset{\text{i.i.d.}}{\sim}\;
\mathcal N\!\left(0,\ \tfrac12 P(\ell)\,\left(\tfrac{360}{2\pi a}\right)^{\!2}\right).
$$

The factor $\tfrac12$ splits the complex variance over two real degrees of
freedom; the prefactor is a unit / discretisation conversion (degrees ↔
radians + pixel area).

<!--
Speaker: This is the actual simulation recipe. We choose cosmological parameters, evaluate the power spectrum on a two-dimensional Fourier grid, draw Gaussian real and imaginary Fourier coefficients, scale them by the square root of the power spectrum, enforce Hermitian symmetry so that the inverse transform is real, and then apply the inverse FFT. The important point is that sampling a Gaussian random field is easy in Fourier space because the covariance is diagonal there.
-->

---

# Why $P(\ell)$ is sufficient — Isserlis' theorem

For a mean-zero Gaussian random vector, *all* moments are determined by
covariances via **Wick / Isserlis**:

$$
\mathbb E[\,x_{i_1} x_{i_2}\dots x_{i_{2n}}\,]
= \sum_{\text{pairings }P}\,\prod_{\{a,b\}\in P} C_{a,b}.
$$

Odd moments vanish; all even moments factor through pairwise covariances.

<div class="mt-6">

**Consequence.** For a stationary Gaussian field, the power spectrum
$P(\ell)$ is a **sufficient statistic**: the joint distribution of
arbitrarily many pixel values is functionally determined by $P$ alone.

</div>

<div class="mt-4 opacity-80 italic text-sm">
Information you can extract beyond $P(\ell)$ — peaks, voids, filamentary
structure — exists only when the field is *not* purely Gaussian.
That is precisely the regime of interest in late-time cosmology.
</div>

<!--
Speaker: This is the formal reason why the power spectrum is enough for a Gaussian field. For Gaussian variables, all higher-order moments are determined by pairwise covariances. Odd moments vanish and even moments factor into sums of covariance products. Therefore, if the field is Gaussian and stationary, the power spectrum contains all statistical information. Any statistic beyond the power spectrum can only add information once the field becomes non-Gaussian.
-->

---
layout: section
---

# Part II

## Summary Statistics

<!--
Speaker: Now we move to summary statistics. This is where the assignment begins to leave the ideal Gaussian case. Once the field is not exactly Gaussian, the power spectrum is no longer sufficient, but the full map is too high-dimensional to model directly.
-->

---

# Why compression is necessary

The map lives in $\mathbb R^{4096}$. The parameters live in $\mathbb R^2$.
Direct inference asks us to estimate

$$
p(\theta \mid x), \qquad \theta \in \mathbb R^2,\ x \in \mathbb R^{4096}.
$$

<div class="grid grid-cols-2 gap-8 mt-6">

<div>

**The curse of dimensionality.** Estimating a $d$-dim density to fixed accuracy
needs $n \sim \varepsilon^{-(2s+d)/(2s)}$ samples (Stone, 1980). Doable for
$d \lesssim 10$, hopeless for $d \gtrsim 100$.

</div>

<div>

**Compression.** Replace $x$ with a *summary*

$$
s : \mathbb R^{4096} \to \mathbb R^d, \quad d \ll 4096,
$$

chosen so that $p(\theta \mid s) \approx p(\theta \mid x)$.

</div>

</div>

<div class="mt-6 text-sm opacity-80 italic">
The choice of $s$ is the central modelling decision in cosmological
parameter inference.
</div>

<!--
Speaker: The map has 4096 pixel values, while the parameter vector has only two components. Directly estimating a likelihood or posterior involving a 4096-dimensional observation is statistically impossible with the simulation budgets we have. This is the curse of dimensionality. The practical solution is to compress the map into a low-dimensional summary statistic (s(x)), ideally preserving the information about (\theta). The entire challenge is choosing a summary that is small enough to model but informative enough for inference.
-->

---

# Handcrafted summaries — the music analogy

How do you describe a piece of music with a few numbers? *“Lots of bass, mid
mids, very little treble.”*

<div class="grid grid-cols-2 gap-8 mt-4">

<div>

**For audio.** Decompose into pure frequencies, group into bass / mid / treble,
measure loudness in each band.

**For 2D images.** Same idea. *Frequency* is now $\ell = \|\mathbf k\|$ —
**low** $\ell$ are big blobs, **high** $\ell$ are fine grain.

</div>

<div>

**Six log-spaced bands** of $\ell$:

$$
\hat P(\ell_b) = \frac{1}{N_b} \sum_{\mathbf l\,\in\,\text{band}\,b}
|\tilde x(\mathbf l)|^2.
$$

After taking $\log$, the six numbers are *decibel-like* descriptors of the
map across scales.

</div>

</div>

<div class="mt-4">

The log is essential: a band-power estimator is $\chi^2$-distributed, with
variance scaling like $P(\ell)^2$. Bartlett's trick — taking $\log$ — makes
it approximately Gaussian and stabilises variance.

</div>

<!--
Speaker: A useful analogy is audio compression. If I describe music by bass, midrange, and treble, I am not keeping the waveform, but I keep information about the frequency content. The same idea applies to images. We Fourier transform the map, group modes into radial bands, and measure average power in each band. Taking logs stabilises the variance and makes the band-power summaries closer to Gaussian. These six log-bandpowers capture spatial structure across scales.
-->

---

# Two complementary slices of the data

<div class="grid grid-cols-2 gap-8 mt-4">

<div>

**Spatial / Fourier features** — what is *next to* what?

$$
\bigl[\,\log \hat P(\ell_1),\,\dots,\,\log \hat P(\ell_6)\,\bigr]
$$

Translation-invariant, rotation-invariant, scale-organised.

</div>

<div>

**Pixel-PDF moments** — ignoring spatial structure, how is the brightness
*distributed*?

$$
[\,\sigma,\;\mathrm{skew}[z],\;\mathrm{kurt}[z]-3\,], \quad z = (x-\bar x)/\sigma.
$$

Invariant under random pixel shuffling.

</div>

</div>

<div class="mt-6">

Stack into a 9-dimensional summary

$$
s(x) = \bigl[\,\log\hat P_1,\dots,\log\hat P_6,\ \sigma,\ \mathrm{skew},\ \mathrm{kurt}-3\,\bigr] \in \mathbb R^9.
$$

</div>

<div class="mt-4 opacity-80 italic text-sm">
About a 450× compression. Together the two slices ask: "what is the spatial
arrangement?" and "what is the value distribution?".
</div>

<!--
Speaker: The handcrafted summary combines two different views of the map. The Fourier band powers capture spatial correlations: they know what is next to what. The pixel moments ignore spatial arrangement and only look at the distribution of pixel values. These moments can detect asymmetry and heavy tails. Together, the six band powers plus standard deviation, skewness, and excess kurtosis form a nine-dimensional summary. This is a massive compression, but it preserves two complementary kinds of information.
-->

---

# Limitation of moments

Two images can have **identical pixel-PDF moments** and yet very different
spatial structure. Conversely, two images can have **identical band powers**
and very different pixel-PDFs.

<div class="grid grid-cols-2 gap-8 mt-6">

<div>

**Smooth Gaussian texture**

- pixel-PDF: symmetric, kurtosis ≈ 3
- power spectrum: red, declining gently

</div>

<div>

**Filamentary non-Gaussian texture**

- pixel-PDF: heavy positive tail (clusters), kurtosis $\gg 3$
- power spectrum: similar amplitude, *slightly* enhanced at small scales

</div>

</div>

<div class="mt-6">

A Gaussian field is uniquely determined by $P(\ell)$. A *non*-Gaussian field
is not — peak counts, Minkowski functionals, wavelet scattering coefficients
all carry information that low-order moments + power spectrum miss.

</div>

<!--
Speaker: The limitation is that neither family of summaries is sufficient in the non-Gaussian regime. Pixel moments do not know where pixels are located, so shuffling the image preserves them. Band powers retain spatial-frequency information but do not fully capture phase information or morphology. Therefore, two maps can agree on these summaries and still look very different. This motivates both richer handcrafted summaries and learned summaries.
-->

---

# Linear vs nonlinear cosmology

<div class="grid grid-cols-2 gap-8 mt-2">

<div>

**Early universe / large scales.** Density perturbations are small,
$|\delta| \ll 1$, evolution is approximately linear, the field stays Gaussian.

$$
P(\ell) \text{ is sufficient.}
$$

</div>

<div>

**Late universe / small scales.** Gravity is nonlinear:

$$
\ddot\delta + 2H\dot\delta = 4\pi G \bar\rho\,\delta + \mathcal{O}(\delta^2).
$$

This *generates* coupling between modes — clusters, voids, filaments — and the
resulting field is **not Gaussian**.

</div>

</div>

<div class="mt-6">

Implication: $P(\ell)$ alone is no longer a sufficient statistic for
cosmological parameters in the regime current weak-lensing surveys probe.

</div>

<div class="mt-4 opacity-80 italic text-sm">
Hence the practical interest in (a) more elaborate hand-crafted summaries
and (b) learned summaries from data.
</div>

<!--
Speaker: In the early universe and on very large scales, density perturbations are small, the evolution is close to linear, and Gaussianity is approximately preserved. In that regime, the power spectrum is close to sufficient. But at late times and on small scales, gravity becomes nonlinear. Modes couple, clusters and filaments form, and the field becomes non-Gaussian. This is the regime where the power spectrum alone is not enough and where summary statistics become essential.
-->

---
src: ./chapters/sbi-inference.md
---

---
layout: section
---

# Recap

<!--
Speaker: This final section summarises the conceptual progression. The assignment starts from a setting where everything is analytically clean and then gradually removes assumptions until we reach simulation-based inference.
-->

---

# Conceptual evolution

```mermaid
flowchart TD
  A["Gaussian random fields<br/><i>P(ℓ) is sufficient</i>"]
  B["Hand-crafted summaries<br/><i>band-powers + moments</i>"]
  C["Gaussian likelihood on s<br/><i>3.2: fiducial Σ, grid μ̂(θ)</i>"]
  D["Mixture density network<br/><i>3.3: K modes, NN-parametrised</i>"]
  E["CNN representation<br/><i>4.: learned summary z_ψ</i>"]
  F["Normalizing flows<br/><i>modern SBI</i>"]
  A --> B --> C --> D
  B --> E
  D --> F
  E --> F
```

<div class="mt-4 opacity-80 italic text-sm">
The progression is a steady relaxation of restrictive assumptions: from
"the field is exactly Gaussian" to "anything we can simulate, we can
infer".
</div>

<!--
Speaker: This diagram shows the intellectual path of the assignment. For Gaussian random fields, the power spectrum is sufficient. Once we move to non-Gaussian maps, we introduce handcrafted summaries. Then we use a Gaussian likelihood on those summaries. A Gaussian mixture relaxes that likelihood model. A CNN tries to learn the summary instead of hand-designing it. Finally, normalizing flows represent the modern SBI direction: learning flexible posterior distributions from simulations.
-->

---

# Statistical concepts you have used

<div class="grid grid-cols-2 gap-8 mt-2 text-sm">

<div>

**Sufficient statistic** — a function of the data that retains all information
about the parameter. $P(\ell)$ for a Gaussian field; learned $z_\psi$ in the
nonlinear regime.

**Posterior inference** — Bayes' rule, log-sum-exp normalisation, HPD credible
regions.

**Density estimation** — non-parametric (KDE), parametric (Gaussians,
mixtures), neural (MDN, flow).

</div>

<!--
Speaker: This slide lists the statistical concepts that appeared throughout the assignment. The key idea is sufficient statistics: preserving all information about the parameters. We also used posterior inference, density estimation, representation learning, amortised inference, and the curse of dimensionality. These are not isolated techniques. They all answer the same question: how do we infer low-dimensional physical parameters from high-dimensional stochastic data?
-->

<div>

**Representation learning** — learning a low-dimensional, task-relevant
coordinate system for the data.

**Amortised inference** — pay the training cost once, evaluate posteriors at
$\mathcal O(1)$ cost per new observation.

**Curse of dimensionality** — sample requirements scale as $\varepsilon^{-d/s}$;
controls when each method is viable.

</div>

</div>

---

# Outlook

<div class="grid grid-cols-2 gap-8 mt-4">

<div>

**Nonlinear cosmology.** Modern surveys (DES, KiDS, LSST, Euclid) probe deep
into the regime where $P(\ell)$ is *not* sufficient. Wavelet scattering,
field-level inference, and learned summaries are now standard tools.

**Differentiable simulators.** When the simulator is differentiable
($\theta\to x$), gradient information lets you skip density estimation
entirely (variational inference, score matching).

</div>

<!--
Speaker: The broader context is modern cosmology. Current surveys probe nonlinear regimes where the power spectrum is not sufficient. This is why field-level inference, wavelet summaries, learned representations, and simulation-based methods are now important. But as the methods become more powerful, calibration becomes harder. The main open questions are not only accuracy, but also coverage, robustness to simulator misspecification, and whether the learned uncertainty is scientifically trustworthy.
-->

<div>

**Foundation models for science.** Pre-train a single representation
$z_\psi$ on many simulated maps; reuse it across multiple inference
tasks (cosmology, lens modelling, deblending).

**Rigour at scale.** As models grow, so do questions about coverage,
uncertainty calibration, and robustness to model mis-specification —
the open problem of simulation-based inference.

</div>

</div>

---
layout: center
class: text-center
---

# Thank you.

<div class="mt-8 text-base opacity-80">
Questions are welcome.
</div>

<div class="abs-bl mx-14 my-12 opacity-60 text-xs">
  Source notebook: <code>DarkMatterMaps.ipynb</code>.<br/>
  Slides built with <a href="https://sli.dev" target="_blank">sli.dev</a>.
</div>

<!--
Speaker: Thank you. I am happy to take questions, especially on the transition from Gaussian random fields to summary-based inference, or on why the learned summaries behave differently from the handcrafted ones.
-->
