# Variational Autoencoder

## Part I. Building the model

## 1. Problem Formulation

Consider $N$ independent observations $x_1,\ldots,x_N$, with

$$
X_1,\ldots,X_N\overset{\mathrm{i.i.d.}}{\sim}P_0,
$$

where $P_0$ is the true but unknown distribution. For image generation, let

$$
x\in\mathcal X\subseteq\mathbb R^{H\times W\times C},
\qquad D=HWC.
$$

We write $x_i$ for a realization of $X_i$ and flatten each image into a vector in $\mathbb R^D$. Our goal is to learn a parametric model $P_\theta$ with two properties.

1. **Distribution matching.** Choose $\theta$ to minimize a discrepancy between the data distribution $P_0$ and the model distribution $P_\theta$. Section 3 will make this choice concrete.

$$
\underset{\theta}{\operatorname{minimize}}\quad
\operatorname{discrepancy}(P_0,P_\theta).
$$

2. **Efficient sampling.** Once we have learned $\theta$, we want to generate new images by drawing $X_{\mathrm{new}}\sim P_\theta$.

Suppose we have a dataset of human faces. Can our model generate a new face? Given a particular image from the dataset, can it evaluate the probability density at that image? A model may make the first task easy while the second remains difficult.

By Section 4 we will have a model that can generate a face in two steps. Learning its parameters from the faces we have will leave us with one difficult integral. We will try three ways of handling this integral and see how they lead us to the variational autoencoder (VAE).

**Notation.** We use $P$ for a distribution and $p$ for its density or probability mass function when it exists. We use $d$ for the dimension of the latent variable, $D$ for the dimension of an image, and $K$ for the number of Monte Carlo samples per image.

## 2. How to Sample from a Distribution

A deterministic algorithm given the same input always returns the same output. To sample from a nondegenerate distribution, we need a source of randomness. How simple can this source be?

**Theorem 2.1 (Randomization lemma).** Let $P_0$ be a probability measure on a standard Borel space $\mathcal X$. There exists a measurable map $G:[0,1]\to\mathcal X$ such that

$$
U\sim\mathcal U(0,1)\allowbreak\quad\Longrightarrow\quad G(U)\sim P_0.
$$

*Proof.* We first consider a distribution $\nu$ on $[0,1]$. Let $F(t)=\nu([0,t])$. We want the event $Q(U)\le t$ to have probability $F(t)$. We already know an event with exactly this probability, namely $U\le F(t)$.

For $0<u<1$, define the generalized inverse

$$
Q(u)=\inf\{s\in[0,1]\mid F(s)\ge u\}.
$$

This set is nonempty since $F(1)=1$. If $u\le F(t)$, then $t$ belongs to the set, so $Q(u)\le t$. Conversely, by monotonicity and right continuity, $F(Q(u))\ge u$. Indeed, we can take a sequence in the set decreasing to its infimum. Thus $Q(u)\le t$ implies $u\le F(t)$. It follows that

$$
\Pr(Q(U)\le t)\allowbreak=\Pr(U\le F(t))=F(t).
$$

Hence $Q(U)\sim\nu$. The function $Q$ is measurable since it is monotone. We can define its endpoint values arbitrarily, as $U$ hits either endpoint with probability zero.

For the general case, use the equivalent definition of a standard Borel space. There is a measurable bijection $b$ from $\mathcal X$ onto a Borel subset $B$ of $[0,1]$ with a measurable inverse. This includes the usual discrete and Euclidean image spaces.

Take $\nu$ to be the distribution of $b(X)$ for $X\sim P_0$. Then $Q(U)\in B$ almost surely. Define $G(u)=b^{-1}(Q(u))$ whenever $Q(u)\in B$ and set $G(u)$ to a fixed point of $\mathcal X$ otherwise. For any measurable $A\subseteq\mathcal X$,

$$
\Pr(G(U)\in A)\allowbreak=\nu(b(A))=P_0(A).
$$

This proves the claim. $\square$

The construction also works when $F$ has jumps. A jump of size $a$ assigns an interval of length $a$ to a single outcome. We never assumed that $P_0$ has a density.

<!-- figure: inverse-sampling | From a uniform draw to three outcomes | Each dot marks the midpoint of one of 20 equal intervals. All points in the middle band map to B. Widening the band increases the probability of B by exactly the width added. -->

### A Gaussian latent variable

**Corollary 2.2 (Gaussian source).** For any integer $d\ge1$, there exists a measurable map $G^*:\mathbb R^d\to\mathcal X$ such that

$$
Z\sim\mathcal N(0,I_d)\allowbreak\quad\Longrightarrow\quad G^*(Z)\sim P_0.
$$

*Proof.* Let $\Phi$ be the standard normal distribution function. Since $Z_1\sim\mathcal N(0,1)$, for $0<u<1$ we have

$$
\Pr(\Phi(Z_1)\le u)
\allowbreak=\Pr(Z_1\le\Phi^{-1}(u))
\allowbreak=\Phi(\Phi^{-1}(u))=u.
$$

Hence $\Phi(Z_1)\sim\mathcal U(0,1)$. Taking $G^*(z)=G(\Phi(z_1))$ in Theorem 2.1 gives the desired result. $\square$

Corollary 2.2 guarantees that a measurable map exists. Whether a neural network can represent it and whether we can learn it from finitely many images are separate questions. We can try a neural network $G_\theta$ as our map. To sample from this model, we draw

$$
Z\sim\mathcal N(0,I_d),\qquad X=G_\theta(Z).
$$

In this model, $Z$ is a **latent variable** with standard Gaussian density $p(z)$. A real photograph comes with pixel values $x$. The idea that a hidden draw $z$ accounts for those pixels is a modeling assumption.

The model distribution $P_\theta$ is the **pushforward distribution** of the standard Gaussian under $G_\theta$,

$$
P_\theta=(G_\theta)_\#\mathcal N(0,I_d).
$$

In other words, the probability of generating an image in a measurable set $A$ is

$$
P_\theta(A)
\allowbreak=\Pr(G_\theta(Z)\in A)
\allowbreak=\int_{\{z\,:\,G_\theta(z)\in A\}}p(z)\,\mathrm dz.
$$

Learning the generator means choosing $\theta$ so that this distribution is close to $P_0$.

Two points are worth mentioning. First, the map need not be unique. Since $Z$ and $-Z$ have the same distribution, $G_\theta(Z)$ and $G_\theta(-Z)$ also have the same distribution.

Second, the proof used only one Gaussian coordinate. Why would we ever use $d=128$? Section 3 shows what changes when we restrict the map to a class of continuous functions commonly used in neural networks.

## 3. Choosing a Discrepancy and a Generator

### Which discrepancy should we use?

Even if we had never seen a real face, we could compute the Jacobian $J_\theta G_\theta(z)$ wherever the network is differentiable. For a small parameter change $\Delta\theta$, the product $J_\theta G_\theta(z)\,\Delta\theta$ predicts how the pixels of this generated face will change. Which changes bring the distribution of generated faces closer to $P_0$? We need a **training objective** to answer that question.

Our dataset contains images $x_i$ without paired latent codes $z_i$. One option is to compare real and generated samples directly using maximum mean discrepancy. Here we choose **maximum likelihood estimation (MLE)**. If the model admits a density, each observed image contributes $\log p_\theta(x_i)$ to the objective. In a latent variable model, the marginal density accounts for all possible codes, so we can score an image without choosing a code for it.

For a gradient ascent step we need $\nabla_\theta\log p_\theta(x_i)$ or a suitable estimate of it. We can sometimes estimate this gradient without first computing $p_\theta(x_i)$ exactly. What discrepancy between distributions does this choice of objective minimize?

**Lemma 3.1 (Forward KL and maximum likelihood).** Suppose $p_0$ and $p_\theta$ are densities with respect to a common measure and the following expectations are finite. Then

$$
\arg\min_\theta D_{\mathrm{KL}}(P_0\|P_\theta)
\allowbreak=\arg\max_\theta\mathbb E_{X\sim P_0}[\log p_\theta(X)].
$$

*Proof.* By the definition of the Kullback–Leibler (KL) divergence,

$$
D_{\mathrm{KL}}(P_0\|P_\theta)
\allowbreak=\mathbb E_{X\sim P_0}\left[\log\frac{p_0(X)}{p_\theta(X)}\right]
\allowbreak=\mathbb E_{X\sim P_0}[\log p_0(X)]
\allowbreak-\mathbb E_{X\sim P_0}[\log p_\theta(X)].
$$

The first term is constant in $\theta$. Removing it and changing the sign gives the result. $\square$

We can estimate the second expectation using our dataset. For independent observations, the likelihood is a product. Taking its logarithm gives

$$
\log\prod_{i=1}^N p_\theta(x_i)=\sum_{i=1}^N\log p_\theta(x_i).
$$

The empirical estimator is therefore

$$
\hat\theta_{\mathrm{MLE}}\in\arg\max_\theta
\frac1N\sum_{i=1}^N\log p_\theta(x_i).
$$

**Why take the logarithm?** For one observation, maximizing its density or its log density gives the same answer. With several observations, summing densities changes the objective. The logarithm lets us add the contributions to the joint log likelihood. It also explains why knowing $p_0(x)$ is unnecessary. We only need samples from $P_0$.

If we reverse the KL, the term $\mathbb E_{X\sim P_\theta}[\log p_0(X)]$ depends on $\theta$. We cannot drop it, and our dataset does not tell us how to evaluate $p_0$ at a generated image.

For the rest of this note, we treat images as continuous observations in $\mathbb R^D$. For quantized pixels, one can instead specify a discrete observation model or add dequantization noise before fitting a continuous density.

### Which transformation should we use?

For the deterministic model $X=G_\theta(Z)$, knowing $Z=z$ determines the entire image. The conditional distribution is a point mass,

$$
P_\theta(\mathrm dx\mid z)=\delta_{G_\theta(z)}(\mathrm dx).
$$

A point mass conditional on $z$ can still give a continuous marginal. For instance, if $G_\theta$ is the identity, the marginal is Gaussian. The dimensions and regularity of the map matter.

**Theorem 3.2 (A low-dimensional generator).** Suppose $d<D$ and $G:\mathbb R^d\to\mathbb R^D$ is Lipschitz on every bounded cube. Then $G(\mathbb R^d)$ has $D$-dimensional Lebesgue measure zero. Consequently, $G(Z)$ has no density with respect to $D$-dimensional Lebesgue measure.

*Proof.* Fix $R>0$. Let $L$ be a Lipschitz constant of $G$ on $[-R,R]^d$. Divide each side into $n$ equal parts. We obtain $n^d$ small cubes, each of diameter $2R\sqrt d/n$.

Take a point $z_0$ in one small cube. For any $z$ in the same cube,

$$
\|G(z)-G(z_0)\|\allowbreak\le L\|z-z_0\|
\allowbreak\le\frac{2LR\sqrt d}{n}.
$$

Thus the image of each small cube fits inside a $D$-dimensional cube of side length $4LR\sqrt d/n$. The total volume of this cover is at most

$$
n^d\left(\frac{4LR\sqrt d}{n}\right)^D
\allowbreak=(4LR\sqrt d)^D n^{d-D}\longrightarrow0.
$$

Hence the image of $[-R,R]^d$ has zero volume. Taking the countable union over positive integers $R$ gives the same result for $G(\mathbb R^d)$. Each image of a closed bounded cube is compact, so the union is measurable.

By construction, $\Pr(G(Z)\in G(\mathbb R^d))=1$. If $G(Z)$ had a density, integrating it over this set of zero volume would give zero. This is a contradiction. $\square$

**What happens to maximum likelihood?** Suppose $P_0$ has a density with respect to $D$-dimensional Lebesgue measure. For each fixed $\theta$, let $S=G_\theta(\mathbb R^d)$. The model puts all its mass on $S$, while Theorem 3.2 gives $P_0(S)=0$. Thus

$$
P_\theta(S)=1,\quad P_0(S)=0,
\allowbreak\qquad P_\theta(S^c)=0,\quad P_0(S^c)=1.
$$

The data fall in $S^c$ almost surely, yet the model assigns $S^c$ zero probability. Hence $P_0$ is not absolutely continuous with respect to $P_\theta$, and

$$
D_{\mathrm{KL}}(P_0\|P_\theta)=\infty.
$$

Every generator in this class has the same infinite forward KL. The finite-expectation argument in Lemma 3.1 no longer applies, and there is no ordinary $D$-dimensional model density to evaluate at a photograph. The measurable map in Corollary 2.2 was free of the Lipschitz restriction that led to this problem.

One way to obtain a density is to take $d=D$ and use a differentiable bijection with a differentiable inverse. The change-of-variables formula gives

$$
p_\theta(x)=p(G_\theta^{-1}(x))\left|\det J_{G_\theta^{-1}}(x)\right|.
$$

This leads to normalizing flows. Can we keep $d<D$ and still build a model with a density on the full image space?

## 4. A Probabilistic Latent Variable Model

### 4.1 From a deterministic map to a conditional distribution

In Section 3, choosing a latent code fixed every pixel of the image. We can express the same assumption in terms of a conditional distribution,

$$
X=G_\theta(Z)\ \text{almost surely}
\allowbreak\quad\Longleftrightarrow\quad
P_\theta(\mathrm dx\mid z)=\delta_{G_\theta(z)}(\mathrm dx).
$$

The equality on the right holds for almost every $z$ under the prior. **Does a given code have to determine the entire image?**

For efficient generation, we only need two easy sampling steps. First draw a code from the prior. Then draw an image from the distribution specified by that code. If we choose a conditional distribution with a density, we can write the two steps as

$$
Z\sim p(z),
\allowbreak\qquad X\mid Z=z\sim p_\theta(x\mid z).
$$

This gives us a way to generate images. For maximum likelihood we must also be able to assign a density to an observed image $x$ when its code is unknown. Does a density for each conditional distribution suffice?

### 4.2 When does the marginal density exist?

**Theorem 4.1 (Existence of a marginal density).** Suppose $Z$ has density $p(z)$. For almost every $z$ under the prior, suppose the conditional distribution of $X$ given $Z=z$ has a density $p_\theta(x\mid z)$ with respect to $D$-dimensional Lebesgue measure. Assume this density is jointly measurable in $(x,z)$. Then the marginal distribution of $X$ has density

$$
p_\theta(x)
\allowbreak=\int p_\theta(x\mid z)p(z)\,\mathrm dz.
$$

*Proof.* Let $A$ be any Borel subset of $\mathbb R^D$. The law of total probability gives

$$
P_\theta(X\in A)
\allowbreak=\int P_\theta(X\in A\mid Z=z)\,p(z)\,\mathrm dz
\allowbreak=\int\left(\int_A p_\theta(x\mid z)\,\mathrm dx\right)p(z)\,\mathrm dz.
$$

The integrand is nonnegative and jointly measurable. Tonelli's theorem lets us exchange the order of integration,

$$
P_\theta(X\in A)
\allowbreak=\int_A\left(\int p_\theta(x\mid z)p(z)\,\mathrm dz\right)\mathrm dx.
$$

The inner integral is a nonnegative measurable function of $x$. Taking $A=\mathbb R^D$ shows that it integrates to one. Since the identity holds for every $A$, this function is a density of $X$. $\square$

Theorem 4.1 works even when $d<D$. Theorem 3.2 concerned images confined to the range of a low-dimensional map. Here, even at a fixed code, the conditional distribution can spread probability over a set of positive $D$-dimensional volume. The theorem guarantees existence. Whether the marginal density is positive at every image still depends on the conditional distribution we choose.

### 4.3 Choosing a conditional distribution

What do we need from the distribution of images at a given code?

1. It should have a density on the image space.
2. We should be able to draw an image efficiently.
3. We should be able to evaluate the conditional density at an observed image.
4. We should be able to parameterize it with a neural network and train the network by gradient methods.

An **isotropic Gaussian** meets all four requirements. Fix $\sigma_x>0$ and let the network specify the mean,

$$
p_\theta(x\mid z)
\allowbreak=\mathcal N\!\left(x\mid G_\theta(z),\sigma_x^2 I_D\right).
$$

To sample, draw $\eta$ independently of $Z$ and set

$$
X=G_\theta(Z)+\sigma_x\eta,
\allowbreak\qquad\eta\sim\mathcal N(0,I_D).
$$

We call $G_\theta$ the **decoder**. In Section 3 its output was the entire generated image. Now its output is the conditional mean $\mathbb E_\theta[X\mid Z=z]$. If we keep $z$ fixed and redraw $\eta$, the images vary around that same mean.

To evaluate the conditional density, we run the decoder once and measure the squared distance from its output to $x$,

$$
p_\theta(x\mid z)
\allowbreak=(2\pi\sigma_x^2)^{-D/2}
\exp\left(-\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}\right).
$$

Each Gaussian assigns a positive density to every $x$, so their mixture does too. This removes the support obstruction in Section 3. The finiteness assumptions in Lemma 3.1 still require integrability.

<!-- figure: decoder-noise | How noise gives a curve width | A one-dimensional latent variable traces the curve (z, sin 2z). As the noise scale changes, each dot keeps its latent draw and noise vector. At zero, every dot lies on the curve. Any positive scale gives a density over the entire plane. -->

### 4.4 Returning to maximum likelihood

Combining the standard Gaussian prior with our conditional distribution gives the full generative model,

$$
Z\sim\mathcal N(0,I_d),
\allowbreak\qquad X\mid Z=z\sim\mathcal N(G_\theta(z),\sigma_x^2 I_D).
$$

The two sampling steps give the joint density

$$
p_\theta(x,z)=p_\theta(x\mid z)p(z).
$$

Our dataset contains only the images. By Theorem 4.1, the **marginal likelihood** of one image averages over all possible codes,

$$
p_\theta(x)
\allowbreak=\int p_\theta(x\mid z)p(z)\,\mathrm dz
\allowbreak=\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)].
$$

Substituting this density into the objective from Section 3 gives

$$
\hat\theta_{\mathrm{MLE}}
\allowbreak\in\arg\max_\theta
\frac1N\sum_{i=1}^N
\log\int p_\theta(x_i\mid z)p(z)\,\mathrm dz.
$$

### 4.5 Three ways to approach the same integral

To generate a face, we draw one code and one noise vector. To score an observed face, we must account for all the codes that could have produced it. Fix one image $x$. Its contribution to the objective is

$$
\log p_\theta(x)
\allowbreak=\log\int p_\theta(x\mid z)p(z)\,\mathrm dz.
$$

We can draw from the prior and evaluate the integrand at any $z$. For a neural network decoder, we can rarely evaluate the integral exactly. What can we do with the operations we have?

1. **Estimate the value.** Can we approximate $p_\theta(x)$ well enough to take its logarithm and optimize the result? Section 5 studies how to choose the draws.
2. **Estimate the gradient.** Can we estimate $\nabla_\theta\log p_\theta(x)$ directly, without computing the value of the objective? Section 6 starts by differentiating the integral.
3. **Change the objective.** Can we find a lower bound on $\log p_\theta(x)$ that is easy to optimize? Section 7 asks how tight such a bound can be.

Each section starts from this same expression. We will compare the three answers in Section 8.

## Part II. Three approaches

## 5. Estimating the Likelihood

Suppose we can write down a differentiable estimate of the integral in Section 4.5. Automatic differentiation can then give us the gradient of its logarithm. How accurately must we estimate the integral for this to work?

### 5.1 Monte Carlo under the prior

Fix $x$ and $\theta$. The marginal likelihood is the prior expectation of $p_\theta(x\mid Z)$.

Draw $Z_1,\ldots,Z_K$ independently from $p(z)$. Evaluate the conditional density of **the same observed image** at each draw and average,

$$
\hat p_{\theta,K}(x)
\allowbreak=\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k).
$$

**Lemma 5.1 (Monte Carlo estimation).** Suppose $0<p_\theta(x)<\infty$ and $p_\theta(x\mid Z)>0$ almost surely under the prior. Then $\hat p_{\theta,K}(x)$ is unbiased for $p_\theta(x)$. As $K\to\infty$, the likelihood and log likelihood estimates converge almost surely to $p_\theta(x)$ and $\log p_\theta(x)$, respectively.

*Proof.* Linearity of expectation gives

$$
\mathbb E\!\left[\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right]
\allowbreak=\frac1K\sum_{k=1}^K\mathbb E_{Z_k\sim p(z)}[p_\theta(x\mid Z_k)]
\allowbreak=p_\theta(x).
$$

The strong law of large numbers applies because the summands are independent, identically distributed, nonnegative and have finite mean. The logarithm is continuous at $p_\theta(x)>0$, so the log estimate also converges almost surely. $\square$

### 5.2 Log bias and parameter consistency

**What happens at finite $K$?** The objective uses the logarithm of the estimate. By Jensen's inequality, whenever the log estimate is integrable,

$$
\mathbb E[\log\hat p_{\theta,K}(x)]
\allowbreak\le\log\mathbb E[\hat p_{\theta,K}(x)]
\allowbreak=\log p_\theta(x).
$$

The logarithm is strictly concave, so equality requires the estimate to be constant almost surely. Otherwise the log likelihood estimate is biased downward.

<!-- figure: log-bias | Why the log estimate is biased | Suppose a likelihood estimate is equally likely to be 0.1 or 0.9. Averaging first puts us on the curve at 0.5. Taking logs first puts us halfway along the chord. The vertical gap measures how far the expected log estimate falls below the log of the mean. -->

How large is the bias? Expand the logarithm of the sample average about $p_\theta(x)$. The linear term has expectation zero by unbiasedness. Keeping the quadratic term gives

$$
\mathbb E\!\left[\log\hat p_{\theta,K}(x)\right]
\allowbreak\approx\log p_\theta(x)
\allowbreak-\frac{\operatorname{Var}\!\left(\hat p_{\theta,K}(x)\right)}
{2\,p_\theta(x)^2}.
$$

The approximation depends on the relative error. For example, if the absolute relative error is at most $a<1$, Taylor's theorem bounds the absolute remainder for each realization by

$$
\frac{1}{3(1-a)^3}
\left|\frac{\hat p_{\theta,K}(x)}{p_\theta(x)}-1\right|^3.
$$

This follows from the third derivative $2/t^3$ of $\log t$ on $[1-a,1+a]$. When the estimate is close to zero relative to $p_\theta(x)$, the logarithm can be very negative. Unbiasedness alone gives no such error control.

**Fix $x,\theta$ and increase $K$.** Lemma 5.1 tells us that one image's estimated contribution converges to its exact value. What if we keep the computational budget per image fixed and collect more images instead?

**Fix $K$ and increase $N$.** For each observation $X_i$, draw a fresh batch $Z_{i,1:K}$ from the prior. All these draws are independent of each other and of the data. Use each image’s own batch to evaluate its likelihood estimate. For each fixed $\theta$, if the log estimate is integrable, the strong law gives

$$
\frac1N\sum_{i=1}^N\log\hat p_{\theta,K}(X_i)
\allowbreak\xrightarrow[N\to\infty]{\mathrm{a.s.}}
\mathbb E_{X,Z_{1:K}}\!\left[\log\hat p_{\theta,K}(X)\right].
$$

The gap between this limit and the population log likelihood $\mathbb E_X[\log p_\theta(X)]$ can depend on $\theta$. Their maximizers can therefore differ. Pointwise convergence in $\theta$ alone cannot establish convergence of the maximizers.

For $K=1$, the limiting objective is $\mathbb E_{X,Z}[\log p_\theta(X\mid Z)]$ with $X$ and $Z$ independent. For the Gaussian decoder in Section 4, maximizing it amounts to minimizing the expected squared error of these independent pairs.

**Lemma 5.2 (Independent pairing).** Let $X\sim P_0$ and $Z\sim p(z)$ be independent. Assume $X$ and $G_\theta(Z)$ have finite second moments. Then

$$
\mathbb E\|X-G_\theta(Z)\|^2
\allowbreak=\mathbb E\|X-\mathbb E[X]\|^2
\allowbreak+\mathbb E\|\mathbb E[X]-G_\theta(Z)\|^2.
$$

Thus a decoder that can output the constant $\mathbb E[X]$ minimizes this expected squared error by doing so almost surely.

*Proof.* Add and subtract $\mathbb E[X]$ inside the squared norm. The cross term is

$$
2\mathbb E[(X-\mathbb E[X])^\top(\mathbb E[X]-G_\theta(Z))]
\allowbreak=2\mathbb E[X-\mathbb E[X]]^\top\mathbb E[\mathbb E[X]-G_\theta(Z)]
=0.
$$

The first equality follows from independence. The first squared term in the claim is fixed, and the second is nonnegative. Its minimum is zero exactly when $G_\theta(Z)=\mathbb E[X]$ almost surely. $\square$

Since the distribution of target images is the same for every code, the best prediction under squared error is the pixelwise mean face. In the maximum likelihood objective the average over $Z$ is **inside** the logarithm, so this independent-pairing argument does not apply.

**A counterexample with one latent draw.** Let $\theta\ge 0$ and consider

$$
Z\sim\mathcal N(0,1),
\allowbreak\qquad X\mid Z=z\sim\mathcal N(\theta z,1).
$$

The marginal distribution is $\mathcal N(0,1+\theta^2)$. Take the true parameter to be $2$, so $X_i\sim\mathcal N(0,5)$. Write $[a]_+=\max(a,0)$. To maximize the exact likelihood, first fit the variance $v=1+\theta^2\ge1$. Up to a constant, the average log likelihood is $-\tfrac12\log v-\tfrac{1}{2Nv}\sum_i X_i^2$. Its maximum occurs at the sample second moment if that is at least one, and at $v=1$ otherwise. Hence

$$
\hat\theta_N
\allowbreak=\sqrt{\left[\frac1N\sum_{i=1}^N X_i^2-1\right]_+}
\allowbreak\xrightarrow[N\to\infty]{\mathrm{a.s.}}2.
$$

Now pair each $X_i$ with a fresh prior draw $Z_i$ independent of the data. This draw has no connection to the latent variable that generated $X_i$. Hold the draws fixed while fitting $\theta$. Maximizing the sampled log likelihood amounts to minimizing $\sum_i(X_i-\theta Z_i)^2$ over $\theta\ge0$, giving

$$
\hat\theta_{N,1}
\allowbreak=\left[\frac{\sum_{i=1}^N X_i Z_i}{\sum_{i=1}^N Z_i^2}\right]_+
\allowbreak\xrightarrow[N\to\infty]{\mathrm{a.s.}}0.
$$

The strong law gives both limits since $\mathbb E[X_i^2]=5$, $\mathbb E[Z_i^2]=1$ and independence gives $\mathbb E[X_iZ_i]=0$. The failure at $K=1$ shows that a fixed $K$ **cannot guarantee parameter consistency**. Other models or choices of $K$ may behave differently.

### 5.3 How many draws do we need?

An absolute error of $10^{-8}$ tells us little unless we know the scale of $p_\theta(x)$. To understand the relative variance, compare each conditional density with the marginal density. Bayes' rule introduces the **posterior distribution**,

$$
p_\theta(z\mid x)=\frac{p(z)p_\theta(x\mid z)}{p_\theta(x)}.
$$

Rearranging gives

$$
\frac{p_\theta(x\mid z)}{p_\theta(x)}
=\frac{p_\theta(z\mid x)}{p(z)}.
$$

The left side asks how well $z$ explains $x$ relative to an average prior draw. The right side tells us how much observing $x$ changes the density at $z$. For a region $A$, the posterior probability $\int_A p_\theta(z\mid x)\,\mathrm dz$ is the fraction of the integral for $p_\theta(x)$ contributed by $A$.

**Theorem 5.3 (Relative variance under the prior).** For independent prior draws with $\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)^2]<\infty$,

$$
\frac{\operatorname{Var}(\hat p_{\theta,K}(x))}{p_\theta(x)^2}
\allowbreak=\frac1K\chi^2\!\left(p_\theta(z\mid x)\,\|\,p(z)\right).
$$

Here the Pearson $\chi^2$ divergence measures variation in the posterior-to-prior density ratio.

*Proof.* Independence makes the cross covariances zero. The variance of the average is therefore

$$
\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)
\allowbreak=\frac1K\operatorname{Var}_{Z\sim p(z)}[p_\theta(x\mid Z)].
$$

Divide by $p_\theta(x)^2$. The ratio $p_\theta(x\mid Z)/p_\theta(x)$ has mean one under the prior. Using Bayes' rule,

$$
\frac{\operatorname{Var}_{Z\sim p(z)}[p_\theta(x\mid Z)]}{K\,p_\theta(x)^2}
\allowbreak=\frac1K\int
\left(\frac{p_\theta(x\mid z)}{p_\theta(x)}-1\right)^2p(z)\,\mathrm dz
\allowbreak=\frac1K\int
\left(\frac{p_\theta(z\mid x)}{p(z)}-1\right)^2p(z)\,\mathrm dz.
$$

The last integral is precisely the definition of the Pearson $\chi^2$ divergence from the posterior to the prior. $\square$

A prior draw may produce a realistic smiling face while assigning a very low density to **the particular face in the observed image**, which might show a different expression or head pose. If most of the posterior mass lies in a region rarely visited by the prior, a few draws from that region account for most of the integral.

The formula tells us what matters. Doubling $K$ halves the relative variance. How large $K$ needs to be depends on **the mismatch between the prior and the posterior**.

**How much would increasing $K$ cost?** For fixed $x$ and $\theta$, the mean squared error of the unbiased likelihood estimate equals its variance. For a tolerance $\varepsilon>0$, Theorem 5.3 gives the following requirement on the relative root mean squared error,

$$
\frac{\sqrt{\mathbb E[(\hat p_{\theta,K}(x)-p_\theta(x))^2]}}{p_\theta(x)}
\allowbreak\le\varepsilon
\allowbreak\quad\Longleftrightarrow\quad
K\ge\frac{\chi^2(p_\theta(z\mid x)\|p(z))}{\varepsilon^2}.
$$

If the prior rarely visits the codes that explain this image, the required $K$ can be enormous. Could we draw more often from the regions that contribute most to the integral?

### 5.4 Importance sampling

For this particular $x$, choose a density $q(z)$ that we can sample from and evaluate. Drawing more often from some regions changes their contribution to an average. Dividing by the sampling density corrects this change.

**Theorem 5.4 (Importance sampling).** Suppose $q(z)>0$ wherever $p_\theta(z\mid x)>0$, up to sets of measure zero. For independent draws $Z_1,\ldots,Z_K$ from $q$, the sample average

$$
\frac1K\sum_{k=1}^K\frac{p_\theta(x,Z_k)}{q(Z_k)}
$$

is unbiased for $p_\theta(x)$. Its relative variance is

$$
\frac{\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K
  \frac{p_\theta(x,Z_k)}{q(Z_k)}\right)}{p_\theta(x)^2}
\allowbreak=\frac1K\chi^2\!\left(p_\theta(z\mid x)\,\|\,q(z)\right).
$$

*Proof.* For a single draw, the support condition lets us recover the entire integral,

$$
\mathbb E_q\!\left[\frac{p_\theta(x,Z)}{q(Z)}\right]
\allowbreak=\int_{\{q>0\}}p_\theta(x,z)\,\mathrm dz
\allowbreak=p_\theta(x).
$$

Divide the weight by its mean. By Bayes' rule the result is $p_\theta(Z\mid x)/q(Z)$, whose mean under $q$ is one. Its variance is therefore

$$
\int_{\{q>0\}}\left(\frac{p_\theta(z\mid x)}{q(z)}-1\right)^2q(z)\,\mathrm dz
\allowbreak=\chi^2\!\left(p_\theta(z\mid x)\,\|\,q(z)\right).
$$

Averaging $K$ independent weights divides the variance by $K$. If the second moment is infinite, the average still has infinite second moment since the weights are nonnegative. $\square$

Taking $q(z)=p(z)$ gives Theorem 5.3. Changing $q$ leaves the likelihood unchanged and can change the cost of estimating it dramatically.

### 5.5 Which proposal minimizes the variance?

The integral in the proof is nonnegative. It vanishes exactly when the proposal equals the **posterior** almost everywhere. With this choice every draw gives the same answer,

$$
q(z)=p_\theta(z\mid x)
\allowbreak\quad\Longrightarrow\quad
\frac{p_\theta(x,Z)}{q(Z)}=p_\theta(x)
\quad\text{almost surely}.
$$

<!-- figure: importance-weights | When one draw carries most of the weight | The posterior is standard normal. The proposal has unit variance and a movable mean. Each bar shows one draw’s share of the total weight. Move the mean to zero and all 32 shares become equal. -->

Why can't we use this zero-variance estimate immediately? To evaluate the weight we need the proposal's density at the draw. For the optimal proposal this is $p_\theta(x,z)/p_\theta(x)$, whose normalizing constant is the very integral we wanted. We can compute the relative shares shown above because a common factor cancels. Those shares alone cannot tell us the value of the integral.

The posterior tells us **where to sample** for efficient likelihood estimation. To use this strategy we can seek a tractable proposal close to it.

## 6. Estimating the Gradient

Return to the maximum likelihood objective in Section 4.5. Suppose we never report the value of the objective. Can we still take a step uphill?

### 6.1 Differentiate the integral

In **stochastic gradient ascent**, we can pick one image uniformly from the dataset and take a small step along its log likelihood gradient. The expectation of this gradient over the choice of image equals the gradient of the empirical objective. For the chosen $x$, we therefore need to compute or estimate

$$
\nabla_\theta\log p_\theta(x)
\allowbreak=\frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}.
$$

The prior is fixed. Suppose the conditional density is differentiable in $\theta$ for almost every $z$ under the prior. Assume that, throughout a neighborhood of the current $\theta$, a single function of $z$ bounds the norm of this gradient and is integrable under the prior. We can then differentiate under the integral,

$$
\nabla_\theta p_\theta(x)
\allowbreak=\int \nabla_\theta p_\theta(x\mid z)\,p(z)\,\mathrm dz.
$$

Both integrals are expectations under the same prior. Substitution gives

$$
\nabla_\theta\log p_\theta(x)
\allowbreak=\frac{\mathbb E_{Z\sim p(z)}[\nabla_\theta p_\theta(x\mid Z)]}
{\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)]}.
$$

At any given $z$, both integrands are easy to evaluate. Differentiating the Gaussian density gives

$$
\nabla_\theta p_\theta(x\mid z)
\allowbreak=p_\theta(x\mid z)\,
\bigl(J_\theta G_\theta(z)\bigr)^\top
\frac{x-G_\theta(z)}{\sigma_x^2}.
$$

This is where the Jacobian from Section 3 enters the update. The observed image supplies the residual $x-G_\theta(z)$. Backpropagation applies the transposed Jacobian to this vector without forming the full matrix.

For a nonlinear decoder, the two expectations usually have no convenient closed form.

| Computation | Feasibility |
| --- | --- |
| Sample from $p(z)$ | Easy |
| Sample from $p_\theta(x\mid z)$ | Easy |
| Evaluate $p_\theta(x\mid z)$ | Easy |
| Evaluate $\nabla_\theta p_\theta(x\mid z)$ | Easy |
| Compute the two expectations exactly | Usually difficult |
| Compute $\nabla_\theta\log p_\theta(x)$ exactly | Usually difficult |

Throughout this and the remaining sections, densities have fixed support and are positive where we take logarithms. We assume finite expectations unless stated otherwise. Whenever we differentiate an integral, we assume the derivatives are locally bounded in the parameter by an integrable function, so that differentiation under the integral is valid.

### 6.2 Two sample averages, one gradient estimate

Draw $Z_1,\ldots,Z_K$ independently from the prior. Use the **same draws** in the numerator and denominator of Section 6.1. Since these draws are independent of $\theta$, we can differentiate the sample average from Section 5.1 with them held fixed. The two approaches give exactly the same result,

$$
\frac{\frac1K\sum_{k=1}^K\nabla_\theta p_\theta(x\mid Z_k)}
     {\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)}
\allowbreak=\nabla_\theta\log\hat p_{\theta,K}(x).
$$

We could have approximated the integral and differentiated its logarithm, or differentiated first and approximated both expectations. This equality holds for each batch of draws, even for $K=1$. It says nothing yet about unbiasedness for $\nabla_\theta\log p_\theta(x)$.

**Lemma 6.1 (Normalized weights).** Suppose $p_\theta(x\mid z)>0$ is differentiable in $\theta$ and the prior is fixed. Then

$$
\nabla_\theta\log\hat p_{\theta,K}(x)
\allowbreak=\sum_{k=1}^K
\underbrace{\frac{p_\theta(x\mid Z_k)}
{\sum_{j=1}^K p_\theta(x\mid Z_j)}}_{\text{normalized weight}}
\,\nabla_\theta\log p_\theta(x\mid Z_k).
$$

*Proof.* Differentiate the logarithm and cancel the two factors of $1/K$,

$$
\nabla_\theta\log\hat p_{\theta,K}(x)
\allowbreak=\frac{\sum_{k=1}^K\nabla_\theta p_\theta(x\mid Z_k)}
{\sum_{j=1}^K p_\theta(x\mid Z_j)}.
$$

For each term in the numerator,

$$
\nabla_\theta p_\theta(x\mid Z_k)
\allowbreak=p_\theta(x\mid Z_k)\,\nabla_\theta\log p_\theta(x\mid Z_k).
$$

Substituting and distributing the denominator across the sum gives the result. $\square$

**Fix $x$ and $\theta$, and increase $K$.** Assume $0<p_\theta(x)<\infty$, $\mathbb E_{p(z)}\|\nabla_\theta p_\theta(x\mid Z)\|<\infty$, and that we may differentiate under the integral. Divide both sums in the proof by $K$. By the strong law, the numerator converges almost surely to $\nabla_\theta p_\theta(x)$ and the denominator to $p_\theta(x)$. The limit of the ratio is therefore

$$
\nabla_\theta\log\hat p_{\theta,K}(x)
\allowbreak\xrightarrow[K\to\infty]{\mathrm{a.s.}}
\frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}
\allowbreak=\nabla_\theta\log p_\theta(x).
$$

Together with Lemma 5.1 this gives strong consistency for the likelihood, log likelihood and gradient at a fixed $x,\theta$. At finite $K$ the two sample averages are unbiased for their respective means, but their ratio can be biased. If one draw carries nearly all the weight, it largely determines the update.

A useful diagnostic is the **effective sample size**. Taking the reciprocal of the sum of squared normalized weights gives

$$
\mathrm{ESS}=
\frac{\left(\sum_{k=1}^K p_\theta(x\mid Z_k)\right)^2}
{\sum_{k=1}^K p_\theta(x\mid Z_k)^2}.
$$

Expanding the numerator gives the denominator plus nonnegative cross terms, so the ESS is at least one. By Cauchy–Schwarz,

$$
\left(\sum_{k=1}^K p_\theta(x\mid Z_k)\right)^2
\allowbreak\le K\sum_{k=1}^K p_\theta(x\mid Z_k)^2.
$$

Thus $1\le\mathrm{ESS}\le K$. If the weight is divided equally among a subset of draws and the rest receive zero, the ESS equals the number of draws in that subset.

The ESS only describes the weights we have observed. All $K$ draws could miss an important region and still have similar weights.

### 6.3 Can we write the gradient as one expectation?

In Section 6.1, replace the derivative of the conditional density by the density times its log derivative. The density can then join the prior inside the integral. Which distribution do we get after dividing by $p_\theta(x)$?

**Theorem 6.2 (Fisher's identity).** For a fixed prior $p(z)$ and $p_\theta(x)>0$,

$$
\nabla_\theta\log p_\theta(x)
\allowbreak=\mathbb E_{Z\sim p_\theta(z\mid x)}
  [\nabla_\theta\log p_\theta(x\mid Z)].
$$

*Proof.* In the numerator of Section 6.1 use $\nabla_\theta p_\theta(x\mid z)=p_\theta(x\mid z)\nabla_\theta\log p_\theta(x\mid z)$. Bring the denominator inside the integral to get

$$
\nabla_\theta\log p_\theta(x)
\allowbreak=\int\frac{p(z)p_\theta(x\mid z)}{p_\theta(x)}
\nabla_\theta\log p_\theta(x\mid z)\,\mathrm dz.
$$

By Bayes' rule the fraction is exactly the posterior density $p_\theta(z\mid x)$. $\square$

A small region around $z$ contributes approximately $p(z)p_\theta(x\mid z)\,\mathrm dz$ to the marginal density. Dividing by $p_\theta(x)$ gives its share of the total. The relative change in the total is the average relative change of its contributions, weighted by these shares.

This explains the normalized weights in Lemma 6.1. Bayes' rule gives

$$
\frac{p_\theta(x\mid Z_k)}{\sum_{j=1}^K p_\theta(x\mid Z_j)}
\allowbreak=
\frac{p_\theta(Z_k\mid x)/p(Z_k)}
{\sum_{j=1}^K p_\theta(Z_j\mid x)/p(Z_j)}.
$$

The common factor $p_\theta(x)$ cancels. By weighting the prior draws this way, we were already trying to average the conditional log-density gradients under the posterior.

This identity is special to the derivative of the log. To see what happens if we average the conditional density itself under the posterior, substitute Bayes' rule and expand the second moment,

$$
\mathbb E_{Z\sim p_\theta(z\mid x)}[p_\theta(x\mid Z)]
\allowbreak=\frac{\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)^2]}{p_\theta(x)}
\allowbreak=p_\theta(x)
\allowbreak+\frac{\operatorname{Var}_{Z\sim p(z)}[p_\theta(x\mid Z)]}{p_\theta(x)}.
$$

Simply replacing prior draws by posterior draws in the likelihood estimate would generally overestimate $p_\theta(x)$.

### 6.4 Sampling from the posterior

**Corollary 6.3 (A posterior gradient estimator).** Let $Z_1,\ldots,Z_K$ be independent draws from $p_\theta(z\mid x)$ at the current $\theta$. If the conditional log-density gradient has a finite second moment, then

$$
\mathbb E\!\left[
\frac1K\sum_{k=1}^K\nabla_\theta\log p_\theta(x\mid Z_k)
\right]\allowbreak=\nabla_\theta\log p_\theta(x).
$$

Its covariance decreases in inverse proportion to the number of draws,

$$
\operatorname{Cov}\!\left(
\frac1K\sum_{k=1}^K\nabla_\theta\log p_\theta(x\mid Z_k)\right)
\allowbreak=\frac1K\operatorname{Cov}_{Z\sim p_\theta(z\mid x)}
\!\left(\nabla_\theta\log p_\theta(x\mid Z)\right).
$$

*Proof.* Theorem 6.2 gives the desired mean for each summand. Independence makes the cross covariances vanish. The covariance of the average is therefore

$$
\frac{1}{K^2}\sum_{k=1}^K
\operatorname{Cov}_{Z_k\sim p_\theta(z\mid x)}
\!\left(\nabla_\theta\log p_\theta(x\mid Z_k)\right).
$$

The $K$ terms are identical, leaving the factor $1/K$. $\square$

Notice that $p_\theta(z\mid x)$ depends on $\theta$. We have already taken the derivative in Theorem 6.2. At the current value of $\theta$, we only need to estimate the resulting expectation.

**What must we know about the posterior?** An exact draw suffices for an unbiased gradient estimate. We never evaluate its normalized density. In Section 5.5 the same draw alone would be insufficient to evaluate the importance weight.

For example, a Metropolis–Hastings sampler can use the ratio

$$
\frac{p_\theta(z'\mid x)}{p_\theta(z\mid x)}
\allowbreak=\frac{p_\theta(x,z')}{p_\theta(x,z)}.
$$

The unknown normalizing constant cancels. This makes Markov chain Monte Carlo (MCMC) possible, but running a chain for each image while $\theta$ keeps changing can be expensive. A short chain started away from equilibrium can give biased estimates. Even at equilibrium, correlated draws change the covariance calculation in Corollary 6.3.

Here the posterior tells us **which distribution to average over**. The challenge is to obtain draws from it efficiently.

## 7. Variational Inference

Return once more to Section 4.5. Suppose we are willing to change the objective. Can we get a lower bound on $\log p_\theta(x)$ that we can evaluate by averaging simple terms? How much do we lose by maximizing it?

### 7.1 Move the logarithm inside

Fix $x$ and $\theta$ with $0<p_\theta(x)<\infty$. Choose any density $q(z)$ positive on the same support as $p_\theta(x,z)$ as a function of $z$, up to null sets. Assume the log ratio below is integrable under $q$. The choice of $q$ can depend on this image.

Multiply and divide the integrand by $q(z)$. Since the logarithm is concave, Jensen's inequality gives

$$
\log p_\theta(x)
\allowbreak=\log\mathbb E_q\!\left[\frac{p_\theta(x,Z)}{q(Z)}\right]
\allowbreak\ge\mathbb E_q\!\left[\log\frac{p_\theta(x,Z)}{q(Z)}\right].
$$

The marginal likelihood is also called the **evidence**. We call the expression on the right the **evidence lower bound** (ELBO) and write

$$
\mathcal L(\theta,q;x)
\allowbreak=\mathbb E_q\!\left[\log\frac{p_\theta(x,Z)}{q(Z)}\right].
$$

If we can sample from $q$ and evaluate its density, a single draw gives an unbiased estimate of this bound. An individual draw can land above the log evidence. The inequality holds in expectation.

### 7.2 How tight is the bound?

The left side of Jensen's inequality has the same value for every admissible $q$. The right side changes with $q$. To find out how, factor the joint density in the opposite order, conditioning on the image.

**Lemma 7.1 (Exact gap).** Under the conditions of Section 7.1,

$$
\log p_\theta(x)-\mathcal L(\theta,q;x)
\allowbreak=D_{\mathrm{KL}}\!\left(q(z)\,\|\,p_\theta(z\mid x)\right).
$$

*Proof.* Substitute $p_\theta(x,z)=p_\theta(x)p_\theta(z\mid x)$ inside the logarithm. The first factor is constant in $z$, so

$$
\mathcal L(\theta,q;x)
\allowbreak=\log p_\theta(x)
\allowbreak-\int q(z)\log\frac{q(z)}{p_\theta(z\mid x)}\,\mathrm dz.
$$

The integral is the claimed KL divergence. $\square$

### 7.3 Optimizing over distributions

For fixed $\theta$, imagine that we can vary the entire density $q$. How close can the bound get?

**Theorem 7.2 (Variational representation of the log likelihood).** Over all densities satisfying Section 7.1,

$$
\log p_\theta(x)
\allowbreak=\sup_q\mathcal L(\theta,q;x).
$$

The unique maximizer, up to equality almost everywhere, is $q(z)=p_\theta(z\mid x)$.

*Proof.* By Lemma 7.1, maximizing the bound is equivalent to minimizing the KL divergence to the posterior. This divergence is nonnegative and vanishes only when the two densities agree almost everywhere. The posterior itself is admissible since the log ratio in Section 7.1 is then the finite constant $\log p_\theta(x)$. It attains the supremum. $\square$

This is the **variational** step. We have expressed a number as the optimum of a functional whose argument is a probability density. Restricting the search to a tractable family gives us a way to approximate the posterior by optimizing the bound, even when we cannot evaluate the gap.

## Part III. Inference and learning

## 8. One Posterior, Three Roles

We set out to score one face, decide how to change the decoder, or find a simpler objective. Why did all three calculations pick out the same distribution?

| Question | Likelihood | Gradient | Variational inference |
| --- | --- | --- | --- |
| Quantity | $p_\theta(x)$ | $\nabla_\theta\log p_\theta(x)$ | $\mathcal L(\theta,q;x)$ |
| Tool | Importance sampling | Fisher's identity | Jensen's inequality |
| Role of $p_\theta(z\mid x)$ | Best proposal | Distribution of the draws | Best choice of $q$ |
| Ideal result | Zero variance | Unbiased gradient | Exact log likelihood |
| What is hard? | Evaluating the normalized density | Drawing exact samples | Optimizing over all densities |

### 8.1 What does one latent code contribute?

The joint density $p_\theta(x,z)$ tells us how much a neighborhood of $z$ contributes to the integral. Dividing by the total contribution $p_\theta(x)$ gives the posterior density. The three calculations use these same shares in different ways.

Fix $x$ and a density $q$ as in Section 7.1. For this comparison, write the importance weight and the conditional log likelihood gradient as

$$
W(z)=\frac{p_\theta(x,z)}{q(z)},
\allowbreak\qquad s_\theta(z)=\nabla_\theta\log p_\theta(x\mid z).
$$

**I. Estimate the likelihood.** Average the contributions after correcting for how often $q$ visits each region. By Theorem 5.4,

$$
p_\theta(x)=\mathbb E_q[W(Z)].
$$

**II. Estimate the gradient.** Fisher's identity averages $s_\theta$ under the posterior. To use draws from $q$, multiply by $p_\theta(z\mid x)/q(z)=W(z)/p_\theta(x)$. This gives

$$
\nabla_\theta\log p_\theta(x)
\allowbreak=\frac{\mathbb E_q[W(Z)s_\theta(Z)]}{\mathbb E_q[W(Z)]}.
$$

Replacing both expectations by sample averages gives a ratio that is generally biased at finite $K$. For $q(z)=p(z)$ this is precisely the estimator in Section 6.2.

**III. Optimize a bound.** Move the logarithm inside the first expectation. By Section 7.1,

$$
\mathcal L(\theta,q;x)=\mathbb E_q[\log W(Z)].
$$

Now set $q$ to the posterior. **Every weight equals $p_\theta(x)$.** The likelihood estimate has zero variance. The weights in the gradient cancel, leaving an ordinary posterior average. Jensen's inequality becomes an equality, so the bound is tight. The gradient can still fluctuate because $s_\theta(Z)$ varies with the draw.

### 8.2 Can a wrong distribution give the right gradient?

Take the Gaussian example from Section 5.2 at $\theta=2$ and observe $x=2.5$. Completing the square gives

$$
p_\theta(z\mid x)\propto
\exp\!\left(-\frac{z^2+(2.5-2z)^2}{2}\right)
\allowbreak\propto\exp\!\left(-\frac52(z-1)^2\right).
$$

The posterior is $\mathcal N(1,1/5)$. Try $q=\mathcal N(m,1/5)$ and vary only its mean. The conditional gradient is $z(2.5-2z)$. Its average **without weight correction** is

$$
\mathbb E_q[s_\theta(Z)]
\allowbreak=2.5m-2(m^2+1/5).
$$

At $m=1$ this gives the exact log likelihood gradient $0.10$. Can you find a second value of $m$ that gives the same answer?

<!-- figure: posterior-roles | One proposal, three calculations | Move the mean of q. The first number is the relative variance of one importance weight. The middle number averages the conditional gradient under q without weights. The last is the gap to the log evidence. All three values are exact. -->

At $m=0.25$ the unweighted average also equals $0.10$, even though the two densities differ. The other two calculations detect the difference. For these equal-variance Gaussians, integrating the log density ratio gives a gap of $5(m-1)^2/2$ nats. Completing the square in the second moment of the density ratio gives a relative variance of $\exp(5(m-1)^2)-1$. Both vanish only at $m=1$. Matching one average tells us less than matching the distribution.

What if we used one prior draw, as in Section 6.2? Its normalized weight would be one. Under the standard normal prior the mean of $Z(2.5-2Z)$ is $-2$. In this example the expected update would even point in the wrong direction.

### 8.3 Learning to infer a code

So far we have fixed one face. For a different face the integral will concentrate on different codes. Must we fit a new distribution from scratch every time?

We can train one neural network to take an image $x$ and return the parameters of a distribution over codes,

$$
q_\phi(z\mid x)\approx p_\theta(z\mid x).
$$

We call this network the **encoder**. The decoder maps a code to the parameters of a distribution over images. The encoder goes in the other direction and describes which codes could plausibly explain a given image.

![The encoder maps an image to a distribution over codes. A sampled code passes through the decoder.](/images/vae.svg)

All images share the parameters $\phi$. Once learned, a single forward pass gives us an approximate posterior for a new image. This is called **amortized inference**. What should we optimize to learn $\phi$ along with $\theta$?

## 9. Why Optimize the ELBO?

Each route suggests a possible algorithm. We could use the encoder as a proposal for likelihood estimation, use it to initialize a Markov chain for gradient estimation, or use it as the variational distribution. What does the third choice buy us?

### 9.1 A training signal for the encoder

Fix the decoder. Suppose the encoder covers the posterior for each $\phi$. The exact integral gives $p_\theta(x)$ for every choice of proposal, so

$$
\nabla_\phi\log\mathbb E_{Z\sim q_\phi(z\mid x)}
\!\left[\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right]=0.
$$

Changing the proposal can change the variance of a Monte Carlo estimate. It cannot change the exact likelihood. To learn the proposal from this calculation we would need an additional criterion.

For the variational route, substitute the encoder for $q$ and write the resulting bound as $\mathcal L(\theta,\phi;x)$. Under the conditions of Lemma 7.1,

$$
\mathcal L(\theta,\phi;x)
\allowbreak=\log p_\theta(x)
\allowbreak-D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\right).
$$

For fixed $\theta$, **maximizing the ELBO fits the encoder to the posterior**. We can evaluate the log weight using $p_\theta(x,z)$ and $q_\phi(z\mid x)$ even when we cannot evaluate the exact marginal likelihood or posterior density.

<!-- figure: elbo-gap | Closing the ELBO gap | For one observation, fix the log evidence at −2 and the posterior at the standard normal. Adjust the Gaussian encoder. Matching the means alone leaves a gap if the spreads differ. -->

Over the whole dataset, maximizing the average ELBO over $\phi$ is equivalent to minimizing

$$
\frac1N\sum_{i=1}^N
D_{\mathrm{KL}}(q_\phi(z\mid x_i)\|p_\theta(z\mid x_i)).
$$

We can optimize this bound using the joint density and the encoder density. Neither the marginal likelihood nor the normalized posterior needs to be evaluated.

### 9.2 A training signal for the decoder

Now hold the encoder fixed. Which gradient will we get if we draw a code from it and update the decoder?

**Lemma 9.1 (Reconstruction and prior KL).** If the prior is fixed and the encoder and decoder have separate parameters, then

$$
\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]
\allowbreak-D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right).
$$

The decoder gradient is

$$
\nabla_\theta\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}[\nabla_\theta\log p_\theta(x\mid Z)].
$$

*Proof.* Factor the joint density into the conditional density and the prior. For each $z$,

$$
\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\allowbreak=\log p_\theta(x\mid z)
\allowbreak-\log\frac{q_\phi(z\mid x)}{p(z)}.
$$

Take expectations under the encoder. The first term gives the expected reconstruction log likelihood, and the second subtracts the KL divergence to the prior. Only the first term depends on $\theta$. Differentiating it under the expectation gives the decoder gradient. $\square$

Compare Lemma 9.1 with the weighted gradient in Section 8.1. **One unweighted encoder draw gives an unbiased estimate of the decoder gradient of the ELBO.** To target the likelihood gradient with the same proposal, we can use the ratio of weighted averages. With just one draw its weight cancels. Even though the two updates then coincide, their targets can differ.

If the encoder matches the posterior at the current $\theta$, the two gradients agree there. The example in Section 8.2 shows that they can also agree by coincidence.

**Why should the latent code depend on the image?** One might try setting $q_\phi(z\mid x)=p(z)$ for every image. That makes the KL penalty in Lemma 9.1 zero. It also returns us to the independent pairs in Lemma 5.2. For the fixed-variance Gaussian decoder, the best prediction under that objective is the mean face whenever the decoder can represent it. Conditioning the encoder on $x$ lets different images favor different codes.

The two KL divergences play different roles. The gap in Lemma 7.1 compares the encoder to the **posterior**. The computable penalty in Lemma 9.1 compares it to the **prior**. The reconstruction term rewards the encoder for retaining information about the image.

### 9.3 What changes when we train both networks?

A VAE uses one objective for both sets of parameters,

$$
\max_{\theta,\phi}\;\frac1N\sum_{i=1}^N\mathcal L(\theta,\phi;x_i).
$$

If a shared encoder can recover every image's posterior for each $\theta$, optimizing out $\phi$ recovers the maximum likelihood objective by Theorem 7.2. In a restricted family, some decoders can have posteriors that are easier to approximate than others. The smallest attainable gap can depend on $\theta$ and change which decoder we learn.

**Does tightening the bound also stabilize the weights?** Lemma 7.1 measures the gap by $D_{\mathrm{KL}}(q\|p_\theta(z\mid x))$. Theorem 5.4 measures the relative variance of a single weight by $\chi^2(p_\theta(z\mid x)\|q)$. Notice which distribution appears first. A region that $q$ rarely visits contributes little probability mass to the ELBO expectation, yet a large posterior-to-proposal ratio there can dominate the second moment of the weights.

In Section 8.2 the two discrepancies happened to move together because only the Gaussian mean changed. In general a smaller KL need not give a smaller relative variance. The appeal of the ELBO is that it trains both networks with a single computable objective. We still need a way to differentiate it through the encoder's random draw.

## Part IV. Optimization and implementation

## 10. Stochastic Gradient Estimation

We now optimize the ELBO. To estimate its decoder gradient, we sample from $q_\phi(z\mid x)$ and differentiate the conditional log likelihood with respect to $\theta$. For its encoder gradient, changing $\phi$ also changes which values of $z$ we are likely to sample. How do we account for this change?

### Differentiate the density

Consider a general function $f_\phi(x,z)$ evaluated at a draw from the encoder. For a fixed image $x$,

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]
\allowbreak=\int f_\phi(x,z)q_\phi(z\mid x)\,\mathrm dz.
$$

Changing $\phi$ can change both the value assigned to each $z$ and the probability assigned to its neighborhood. The product rule keeps track of both.

**Theorem 10.1 (Score function identity).** Under the regularity conditions in Section 6,

$$
\nabla_\phi\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}
  \left[\nabla_\phi f_\phi(x,Z)\right]
\allowbreak+\mathbb E_{Z\sim q_\phi(z\mid x)}
  \left[f_\phi(x,Z)\nabla_\phi\log q_\phi(Z\mid x)\right].
$$

Both derivatives inside the expectations hold the sampled value fixed. The gradient $\nabla_\phi\log q_\phi(z\mid x)$ is the **score** of the encoder density.

*Proof.* Differentiate the product inside the integral,

$$
\nabla_\phi\int f_\phi(x,z)q_\phi(z\mid x)\,\mathrm dz
\allowbreak=\int q_\phi(z\mid x)\nabla_\phi f_\phi(x,z)\,\mathrm dz
\allowbreak+\int f_\phi(x,z)\nabla_\phi q_\phi(z\mid x)\,\mathrm dz.
$$

In the second integral, use

$$
\nabla_\phi q_\phi(z\mid x)\allowbreak=q_\phi(z\mid x)\nabla_\phi\log q_\phi(z\mid x).
$$

Both integrals are now expectations under the encoder. $\square$

If the function has no explicit dependence on $\phi$, the first term vanishes. We obtain

$$
\nabla_\phi\mathbb E_{Z\sim q_\phi(z\mid x)}[f(x,Z)]
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}
 \left[f(x,Z)\nabla_\phi\log q_\phi(Z\mid x)\right].
$$

**Does the sampling distribution on the right still depend on $\phi$?** Yes. Its change has already contributed the score term. For example, to estimate the gradient at $\phi=\phi_0$, draw $Z_1,\ldots,Z_K$ independently from $q_{\phi_0}(z\mid x)$ and compute

$$
\frac1K\sum_{k=1}^K
 f(x,Z_k)\left.\nabla_\phi\log q_\phi(Z_k\mid x)\right|_{\phi=\phi_0}.
$$

Differentiating this gradient formula again would ask for a second derivative.

### Apply the identity to the ELBO

The integrand of the ELBO depends explicitly on $\phi$. Holding $x$, $z$ and $\theta$ fixed gives

$$
\nabla_\phi\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\allowbreak=-\nabla_\phi\log q_\phi(z\mid x).
$$

It is tempting to differentiate only this term. What gradient would we get on average?

**Lemma 10.2 (Mean of the score).** Under the conditions of Theorem 10.1,

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}
[\nabla_\phi\log q_\phi(Z\mid x)]=0.
$$

*Proof.* Using the definition of the score and normalization of the density,

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}[\nabla_\phi\log q_\phi(Z\mid x)]
\allowbreak=\int q_\phi(z\mid x)\frac{\nabla_\phi q_\phi(z\mid x)}{q_\phi(z\mid x)}\,\mathrm dz
\allowbreak=\nabla_\phi\int q_\phi(z\mid x)\,\mathrm dz
=\nabla_\phi 1=0.
$$

The second equality uses the fixed support and differentiation under the integral sign. $\square$

Thus differentiating only the explicit dependence gives zero in expectation. The second term of Theorem 10.1 supplies the encoder gradient. By Lemma 10.2 we can subtract any baseline $b(x)$ independent of the draw, since its product with the score has mean zero,

$$
\nabla_\phi\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}\!\Biggl[
 \left(\log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}-b(x)\right)
\allowbreak\nabla_\phi\log q_\phi(Z\mid x)\Biggr].
$$

Setting $b(x)=0$ gives the original score function estimate. A well-chosen baseline can reduce its variance.

When nonzero, the score points in the direction of steepest increase of the log density at the sampled $z$. In gradient ascent, a draw whose log importance weight exceeds the baseline contributes an update in that direction. This works even when the log importance weight cannot be differentiated with respect to $z$.

Our decoder is a differentiable network. It can tell us how the reconstruction would change if we moved $z$ slightly. Can we use this local derivative?

## 11. The Reparameterization Trick

Recall Section 2. We can transform a simple source of randomness to draw a sample. Suppose $\epsilon$ has a fixed density independent of $\phi$ and

$$
Z=T_\phi(x,\epsilon)\sim q_\phi(z\mid x).
$$

If we hold $\epsilon$ fixed and change $\phi$, the sampled value $T_\phi(x,\epsilon)$ can move. This is the **reparameterization trick**.

**Theorem 11.1 (Pathwise gradient).** Suppose the chain rule applies almost surely to the composition of the sampling transformation and the function being averaged, and we may differentiate under the expectation over $\epsilon$. Then

$$
\nabla_\phi\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]
\allowbreak=\mathbb E_\epsilon\!\left[
 \left.\nabla_\phi f_\phi(x,z)\right|_{z=T_\phi(x,\epsilon)}
 \right]
\allowbreak+\mathbb E_\epsilon\!\left[
 \left(\frac{\partial T_\phi(x,\epsilon)}{\partial\phi}\right)^{\!\top}
 \left.\nabla_z f_\phi(x,z)\right|_{z=T_\phi(x,\epsilon)}
 \right].
$$

We use column gradients. The derivative in the first term holds $z$ fixed. The second propagates the derivative through the sampled value using the Jacobian of the transformation.

*Proof.* The sampling transformation gives

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]
\allowbreak=\mathbb E_\epsilon[f_\phi(x,T_\phi(x,\epsilon))].
$$

The distribution of $\epsilon$ is fixed. Move the derivative inside the expectation on the right. For each component $\phi_j$, the chain rule gives

$$
\frac{\mathrm d}{\mathrm d\phi_j}f_\phi(x,T_\phi(x,\epsilon))
\allowbreak=\left.\frac{\partial f_\phi(x,z)}{\partial\phi_j}\right|_{z=T_\phi(x,\epsilon)}
\allowbreak+\sum_{a=1}^d
 \left.\frac{\partial f_\phi(x,z)}{\partial z_a}\right|_{z=T_\phi(x,\epsilon)}
 \frac{\partial T_{\phi,a}(x,\epsilon)}{\partial\phi_j}.
$$

Stacking the components and averaging over $\epsilon$ proves the formula. $\square$

The two gradient identities describe the same change in an expectation. In Theorem 10.1, we hold a location $z$ fixed and track how its density changes. In Theorem 11.1, we hold the random input $\epsilon$ fixed and track how its output moves. Both include the explicit dependence of the integrand on $\phi$.

Theorem 2.1 only guaranteed a measurable transformation. Here we also need **a transformation through which we can differentiate**. Which encoder family makes this easy while also letting us evaluate the KL penalty in Lemma 9.1?

## 12. The Gaussian VAE

We choose a **diagonal Gaussian** encoder. We can sample it by shifting and scaling independent standard normal draws, differentiate through that reparameterization, and compute its KL divergence to the standard Gaussian prior in closed form. The price is conditional independence. For a given $x$, this encoder cannot directly represent correlations between latent coordinates in the posterior.

For each input $x$, the encoder returns a mean vector $\mu_\phi(x)$ and a log variance vector $\log\sigma_\phi^2(x)$. These are the two outputs called `mu` and `logvar` in Section 13. Each log variance can take any real value. Exponentiating gives a positive variance for each latent coordinate,

$$
q_\phi(z\mid x)=
\mathcal N\!\left(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x))\right).
$$

The standard deviation vector $\sigma_\phi(x)$ is the exponential of half the log variance vector. All these operations act coordinate by coordinate.

**Lemma 12.1 (Gaussian reparameterization).** Draw $\epsilon\sim\mathcal N(0,I_d)$. With $\odot$ denoting elementwise multiplication,

$$
Z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon
\allowbreak\quad\Longrightarrow\quad Z\sim q_\phi(z\mid x).
$$

*Proof.* For each coordinate $j$ and real $t$,

$$
\Pr(Z_j\le t\mid x)
\allowbreak=\Pr\!\left(\epsilon_j\le\frac{t-\mu_{\phi,j}(x)}{\sigma_{\phi,j}(x)}\right)
\allowbreak=\Phi\!\left(\frac{t-\mu_{\phi,j}(x)}{\sigma_{\phi,j}(x)}\right).
$$

This is the distribution function of $\mathcal N(\mu_{\phi,j}(x),\sigma_{\phi,j}^2(x))$. Conditional on $x$, each coordinate uses its own independent $\epsilon_j$. Their joint law is the stated diagonal Gaussian. $\square$

<!-- figure: fixed-noise | One draw, two ways to move it | The dashed line connects zero to the mean. Follow the highlighted draw as you move the sliders. Increasing the mean shifts every point equally. Increasing the standard deviation pushes points away from the mean, with the largest changes at the extremes. -->

**Lemma 12.2 (KL to the standard normal).** For this encoder and the standard normal prior,

$$
D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right)
\allowbreak=\frac12\sum_{j=1}^d\left[
\mu_{\phi,j}(x)^2+\sigma_{\phi,j}^2(x)-1-\log\sigma_{\phi,j}^2(x)\right].
$$

*Proof.* Both densities factor over coordinates. Taking the logarithm of their ratio cancels the common factors of $2\pi$ and gives

$$
\log\frac{q_\phi(z\mid x)}{p(z)}
\allowbreak=\frac12\sum_{j=1}^d
\left[z_j^2-\log\sigma_{\phi,j}^2(x)
-\frac{(z_j-\mu_{\phi,j}(x))^2}{\sigma_{\phi,j}^2(x)}\right].
$$

Under the encoder distribution,

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}[Z_j^2]
=\sigma_{\phi,j}^2(x)+\mu_{\phi,j}(x)^2,
\allowbreak\qquad \mathbb E_{Z\sim q_\phi(z\mid x)}\!\left[
\frac{(Z_j-\mu_{\phi,j}(x))^2}{\sigma_{\phi,j}^2(x)}
\right]=1.
$$

Taking the expectation of the log ratio and substituting both moments proves the formula. $\square$

If an encoder variance approaches zero, the term $-\tfrac12\log\sigma_{\phi,j}^2(x)$ diverges. The KL term makes an arbitrarily precise continuous code expensive.

### The loss for one image

For the Gaussian decoder, the reconstruction cost is the squared distance from the input to the decoder mean, divided by twice the observation variance.

**Theorem 12.3 (Negative ELBO for the Gaussian VAE).** With the decoder in Section 4 and the encoder in Lemma 12.1, draw $\epsilon\sim\mathcal N(0,I_d)$ and set $Z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$. Then

$$
-\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E_{\epsilon}
\left[\frac{\|x-G_\theta(Z)\|^2}
{2\sigma_x^2}\right]
\allowbreak+\frac12\sum_{j=1}^d\left[
\mu_{\phi,j}(x)^2+\sigma_{\phi,j}^2(x)-1-\log\sigma_{\phi,j}^2(x)
\right]
\allowbreak+\frac D2\log(2\pi\sigma_x^2).
$$

Replacing the expectation by one fresh draw gives **an unbiased estimate of the negative ELBO** and, under the conditions of Theorem 11.1, an unbiased stochastic gradient of that objective.

*Proof.* Taking the negative logarithm of the conditional Gaussian density yields

$$
-\log p_\theta(x\mid z)
\allowbreak=\frac D2\log(2\pi\sigma_x^2)\allowbreak+\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}.
$$

By Lemma 9.1, the negative ELBO is the expectation of this quantity under $q_\phi(z\mid x)$ plus the KL divergence from the encoder to the prior. Lemma 12.1 converts the expectation to one over Gaussian noise, and Lemma 12.2 evaluates the KL exactly.

For fixed inputs and parameters, only the squared error depends on the draw. The distribution of $\epsilon$ is fixed. Theorem 11.1 allows us to move the encoder derivative inside the expectation, including the path through the sample. The conditions in Section 6 allow the same exchange for the decoder derivative. Adding the gradients of the deterministic terms proves the gradient claim. $\square$

**What reaches the encoder?** Fix one draw of $\epsilon$ and evaluate all derivatives below at $z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$. The one-draw loss has the following derivative with respect to the mean output,

$$
\frac{\partial\,\text{loss}}{\partial\mu_{\phi,j}(x)}
\allowbreak=\frac{\partial}{\partial z_j}
\left[\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}\right]
\allowbreak+\mu_{\phi,j}(x).
$$

For the log variance output the derivative is

$$
\frac{\partial\,\text{loss}}{\partial\log\sigma_{\phi,j}^2(x)}
\allowbreak=\frac{\sigma_{\phi,j}(x)\epsilon_j}{2}
\frac{\partial}{\partial z_j}
\left[\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}\right]
\allowbreak+\frac{\sigma_{\phi,j}^2(x)-1}{2}.
$$

Indeed, the sampled coordinate changes at rate one with respect to the mean and at rate $\sigma_{\phi,j}(x)\epsilon_j/2$ with respect to the log variance. Both encoder outputs receive a reconstruction gradient. Treating the sample as a constant would drop the first term in each derivative.

## 13. Training and Sampling

For a minibatch of $B$ images, we average the losses over images. **We sum the squared errors over pixels and the KL terms over latent coordinates.** Algorithm 1 and the PyTorch code below use one independent latent draw per image for reconstruction and evaluate the KL divergence to the prior exactly. The encoder returns two tensors of shape $(B,d)$, and the decoder returns a tensor with the same shape as the input images.

```algorithm
1. One minibatch update for a Gaussian VAE
Input: Minibatch $x_1,\ldots,x_B$, parameters $\theta,\phi$, fixed observation scale $\sigma_x>0$.
Output: Updated parameters $\theta$ and $\phi$.
**for** $i=1,\ldots,B$ **do**
  Compute $\mu_\phi(x_i)$ and $\log\sigma_\phi^2(x_i)$ with the encoder.
  Draw $\epsilon_i\sim\mathcal N(0,I_d)$ independently.
  $z_i\gets\mu_\phi(x_i)+\exp\!\left(\tfrac12\log\sigma_\phi^2(x_i)\right)\odot\epsilon_i$
  $\text{loss}_i\gets\dfrac{\|x_i-G_\theta(z_i)\|^2}{2\sigma_x^2}$
  $\text{loss}_i\gets\text{loss}_i+\frac12\sum_{j=1}^d\bigl[\mu_{\phi,j}(x_i)^2+\sigma_{\phi,j}^2(x_i)-1-\log\sigma_{\phi,j}^2(x_i)\bigr]$
**end for**
Backpropagate through the samples to compute $\nabla_{\theta,\phi}\!\left(\frac1B\sum_{i=1}^B\text{loss}_i\right)$.
Take one optimizer step on both networks using these gradients.
**return** $\theta,\phi$
```

```python
def vae_loss(x, encoder, decoder, sigma_x):
    mu, logvar = encoder(x)
    eps = torch.randn_like(mu)
    z = mu + (0.5 * logvar).exp() * eps
    mean_x = decoder(z)

    error = (x - mean_x).flatten(1).square().sum(dim=1)
    recon = error / (2 * sigma_x**2)
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
    return (recon + kl.sum(dim=1)).mean()

# The optimizer contains both networks' parameters.
optimizer.zero_grad()
loss = vae_loss(x, encoder, decoder, sigma_x)
loss.backward()
optimizer.step()
```

We omit $D\log(2\pi\sigma_x^2)/2$ since $\sigma_x$ is fixed. To estimate the full negative ELBO, add this constant back. If we learn $\sigma_x$, we must keep its contribution during training as well.

With uniform sampling from the dataset, each draw has mean loss $N^{-1}\sum_i[-\mathcal L(\theta,\phi;x_i)]$ up to the constant. By linearity, so does the minibatch average.

Averaging over all pixels in the reconstruction term alone divides it by $D$ and changes the relative weight of the KL term. The reduction in the code follows Theorem 12.3.

### Generate a new image

At generation time, Algorithm 2 uses the trained decoder in evaluation mode. Draw a latent code from the prior, then add independent observation noise to the decoder mean as in Section 4.

```algorithm
2. Generate images from the trained decoder
Input: Decoder $G_\theta$, number of images $n$, latent dimension $d$, image dimension $D$, observation scale $\sigma_x$.
Output: Independent samples from $p_\theta(x)$.
**for** $i=1,\ldots,n$ **do**
  Draw $z_i\sim\mathcal N(0,I_d)$ from the prior.
  Draw independent observation noise $\eta_i\sim\mathcal N(0,I_D)$.
  $x_i\gets G_\theta(z_i)+\sigma_x\eta_i$
**end for**
**return** $x_1,\ldots,x_n$
```

```python
@torch.no_grad()
def generate(decoder, n, d, sigma_x):
    ref = next(decoder.parameters())
    z = torch.randn(n, d, device=ref.device, dtype=ref.dtype)
    mean_x = decoder(z)
    return mean_x + sigma_x * torch.randn_like(mean_x)
```

Displaying `mean_x` is common. It shows a conditional mean. The last line also draws the observation noise, as required for an exact sample from our Gaussian model. Neither operation needs an input face image or the encoder.

<!-- figure: latent-faces | A walk through latent space | Drag the point or use the sliders to explore the decoder mean. This hand-drawn example assigns expression and head tilt to separate coordinates. A trained decoder can mix these features. Observation noise is omitted. -->

## 14. From the VAE to IWAE

We wanted to learn a model that generates new images. Maximum likelihood led us to a difficult integral. We tried estimating its value in Section 5, estimating the log likelihood gradient directly in Section 6, and replacing the objective by a lower bound in Section 7. The same posterior appeared three times. Which of these calculations did we implement?

The code in Section 13 evaluates the KL divergence to the prior analytically and samples only the reconstruction term. With uniform minibatches and the regularity conditions of Section 6 and Theorem 11.1, backpropagation gives an unbiased estimate of the gradient of the average **negative ELBO**. The gap in Lemma 7.1 explains why a step that improves this bound need not improve the log likelihood.

### Can we combine likelihood estimation and variational inference?

Take $K$ independent draws $Z_1,\ldots,Z_K$ from the encoder for a fixed image $x$. Recall the weight from Section 8.1, now with $q=q_\phi(\cdot\mid x)$,

$$
W(z)=\frac{p_\theta(x,z)}{q_\phi(z\mid x)}.
$$

**Lemma 14.1 (Where we put the logarithm).** Assume $q_\phi(z\mid x)>0$ wherever $p_\theta(z\mid x)>0$, as in Theorem 5.4. Assume positive weights almost surely and finite expectations below. The average weight is unbiased for the marginal likelihood,

$$
\mathbb E\!\left[\frac1K\sum_{k=1}^K W(Z_k)\right]
\allowbreak=p_\theta(x).
$$

Averaging log weights estimates the ELBO. Taking the log after averaging weights gives a bound at least as tight in expectation,

$$
\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E\!\left[\frac1K\sum_{k=1}^K\log W(Z_k)\right]
\allowbreak\le\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K W(Z_k)\right)\right]
\allowbreak\le\log p_\theta(x).
$$

*Proof.* The first identity is Theorem 5.4. By definition, the expected log of each weight is the ELBO. For each realized batch, concavity gives

$$
\frac1K\sum_{k=1}^K\log W(Z_k)
\allowbreak\le \log\!\left(\frac1K\sum_{k=1}^K W(Z_k)\right).
$$

Take expectations to obtain the first inequality. Apply Jensen's inequality again across batches and use the first identity,

$$
\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K W(Z_k)\right)\right]
\allowbreak\le\log\mathbb E\!\left[\frac1K\sum_{k=1}^K W(Z_k)\right]
\allowbreak=\log p_\theta(x).
$$

The last equality uses the support condition. Without it the proposal could miss a region of positive posterior mass. $\square$

The **importance weighted autoencoder (IWAE)** optimizes the expected log of the average weight. At $K=1$ this is the ordinary ELBO. Increasing $K$ in the average of the logs reduces sampling variance when it is finite. Increasing $K$ inside the log can also tighten the bound.

The gradient route reappears here too. Hold $\phi$ and the draws fixed. Differentiating the log of the average weight with respect to $\theta$ gives

$$
\nabla_\theta\log\!\left(\frac1K\sum_{k=1}^K W(Z_k)\right)
\allowbreak=\frac{\sum_{k=1}^K W(Z_k)\nabla_\theta\log p_\theta(x\mid Z_k)}
{\sum_{k=1}^K W(Z_k)}.
$$

This is the sample ratio from Section 8.1. When we can differentiate under the expectation, this estimator is unbiased for the decoder gradient of the IWAE bound. At finite $K$ it is generally biased for the log likelihood gradient. The same calculation has two interpretations because the targets differ.

[The next lecture](/teaching/beyond-vae/#section-3) proves how the bound changes with $K$ and examines the learning signal for the encoder.

We introduced $Z$ to make sampling easy. We introduced $q_\phi(z\mid x)$ once we had to explain an observed image. Finally, we introduced $\epsilon$ to differentiate through a draw from $q_\phi(z\mid x)$. At generation time we draw $Z$ from the prior and $\eta$ for the observation noise. The encoder noise $\epsilon$ is no longer needed.

### Three ways to read the ELBO

For a fixed image $x$, the following three expressions are equal. Each answers a different question.

**How did we obtain the objective?** Change the distribution used for Monte Carlo integration and take the expected log weight,

$$
\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}
\left[\log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
$$

**What does the encoder learn?** With $\theta$ fixed, tightening the bound fits the posterior,

$$
\mathcal L(\theta,\phi;x)
\allowbreak=\log p_\theta(x)
\allowbreak-D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p_\theta(z\mid x)\big).
$$

**What do we compute in practice?** Evaluate a conditional log likelihood and a divergence to a known prior,

$$
\mathcal L(\theta,\phi;x)
\allowbreak=\mathbb E_{Z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]
\allowbreak-D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p(z)\big).
$$

The second expression contains the two quantities we found difficult to evaluate, $p_\theta(x)$ and $p_\theta(z\mid x)$. In the third expression, both have disappeared. This is why we can train the model.

The name **variational autoencoder** now makes sense. During training, the encoder maps an image to a distribution over latent codes and the decoder reconstructs the image from a sampled code. This gives the autoencoder structure. **We learn the encoder by optimizing over a family of approximate posteriors.** This is the variational part.

### Further reading

- Olav Kallenberg (2021). [Foundations of Modern Probability](https://doi.org/10.1007/978-3-030-61871-1), 3rd ed., Lemma 4.22. Theorem 2.1 is the special case with a single target distribution.
- Olivier Cappé, Eric Moulines and Tobias Rydén (2005). [Inference in Hidden Markov Models](https://people.bordeaux.inria.fr/pierre.delmoral/hmm-cappe-moulines-ryden.pdf), Chapter 5. See the discussion of Fisher's identity for latent variable models.
- Diederik P. Kingma and Max Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), Sections 2.2–2.4 and Appendix B. These sections derive the stochastic variational objective, the reparameterization trick and the Gaussian KL.
- Yuri Burda, Roger Grosse and Ruslan Salakhutdinov (2016). [Importance Weighted Autoencoders](https://arxiv.org/abs/1509.00519), Section 3. The expected log of the average importance weight in Lemma 14.1 is the importance-weighted bound.
