# Variational Autoencoder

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

We will start with sampling. By Section 4, we will have a model that can generate a new image given $\theta$. The main difficulty is learning $\theta$ from the images we have. We will see how this difficulty leads us to a variational autoencoder (VAE).

**Notation.** We use $P$ for a distribution and $p$ for its density or probability mass function when it exists. We use $d$ for the dimension of the latent variable, $D$ for the dimension of an image, and $K$ for the number of Monte Carlo samples per image.

## 2. How to Sample from a Distribution

A deterministic algorithm given the same input always returns the same output. To sample from a nondegenerate distribution, we need a source of randomness. How simple can this source be?

**Theorem 2.1 (Randomization lemma).** Let $P_0$ be a probability measure on a standard Borel space $\mathcal X$. There exists a measurable map $G:[0,1]\to\mathcal X$ such that

$$
U\sim\mathcal U(0,1)\quad\Longrightarrow\quad G(U)\sim P_0.
$$

*Proof.* We first consider a distribution $\nu$ on $[0,1]$. Let $F(t)=\nu([0,t])$. We want the event $Q(U)\le t$ to have probability $F(t)$. We already know an event with exactly this probability, namely $U\le F(t)$.

For $0<u<1$, define the generalized inverse

$$
Q(u)=\inf\{s\in[0,1]\mid F(s)\ge u\}.
$$

This set is nonempty since $F(1)=1$. If $u\le F(t)$, then $t$ belongs to the set, so $Q(u)\le t$. Conversely, by monotonicity and right continuity, $F(Q(u))\ge u$. Indeed, we can take a sequence in the set decreasing to its infimum. Thus $Q(u)\le t$ implies $u\le F(t)$. It follows that

$$
\Pr(Q(U)\le t)=\Pr(U\le F(t))=F(t).
$$

Hence $Q(U)\sim\nu$. The function $Q$ is measurable since it is monotone. We can define its endpoint values arbitrarily, as $U$ hits either endpoint with probability zero.

For the general case, use the equivalent definition of a standard Borel space. There is a measurable bijection $b$ from $\mathcal X$ onto a Borel subset $B$ of $[0,1]$ with a measurable inverse. This includes the usual discrete and Euclidean image spaces.

Take $\nu$ to be the distribution of $b(X)$ for $X\sim P_0$. Then $Q(U)\in B$ almost surely. Define $G(u)=b^{-1}(Q(u))$ whenever $Q(u)\in B$ and set $G(u)$ to a fixed point of $\mathcal X$ otherwise. For any measurable $A\subseteq\mathcal X$,

$$
\Pr(G(U)\in A)=\nu(b(A))=P_0(A).
$$

This proves the claim. $\square$

The construction also works when $F$ has jumps. A jump of size $a$ assigns an interval of length $a$ to a single outcome. We never assumed that $P_0$ has a density.

<!-- figure: inverse-sampling | From a uniform draw to three outcomes | Each dot marks the midpoint of one of 20 equal intervals. All points in the middle band map to B. Widening the band increases the probability of B by exactly the width added. -->

### A Gaussian latent variable

**Corollary 2.2 (Gaussian source).** For any integer $d\ge1$, there exists a measurable map $G^*:\mathbb R^d\to\mathcal X$ such that

$$
Z\sim\mathcal N(0,I_d)\quad\Longrightarrow\quad G^*(Z)\sim P_0.
$$

*Proof.* Let $\Phi$ be the standard normal distribution function. Since $Z_1\sim\mathcal N(0,1)$, for $0<u<1$ we have

$$
\begin{aligned}
\Pr(\Phi(Z_1)\le u)
&=\Pr(Z_1\le\Phi^{-1}(u))\\
&=\Phi(\Phi^{-1}(u))=u.
\end{aligned}
$$

Hence $\Phi(Z_1)\sim\mathcal U(0,1)$. Taking $G^*(z)=G(\Phi(z_1))$ in Theorem 2.1 gives the desired result. $\square$

We can therefore learn a transformation of standard Gaussian noise. With a neural network $G_\theta$, the sampling procedure is

$$
Z\sim\mathcal N(0,I_d),\qquad X=G_\theta(Z).
$$

We observe the image $X$ but do not observe the draw $Z$ that produced it. This makes $Z$ a **latent variable**. We use $p(z)$ for its standard Gaussian density.

The model distribution $P_\theta$ is the **pushforward distribution** of the standard Gaussian under $G_\theta$,

$$
P_\theta=(G_\theta)_\#\mathcal N(0,I_d).
$$

In other words, the probability of generating an image in a measurable set $A$ is

$$
P_\theta(A)
=\Pr(G_\theta(Z)\in A)
=\int_{\{z\,:\,G_\theta(z)\in A\}}p(z)\,\mathrm dz.
$$

Learning the generator means choosing $\theta$ so that this distribution is close to $P_0$.

Two points are worth mentioning. First, the map need not be unique. Since $Z$ and $-Z$ have the same distribution, $G_\theta(Z)$ and $G_\theta(-Z)$ also have the same distribution.

Second, the proof used only one Gaussian coordinate. Why would we ever use $d=128$? The proof allows any measurable map. It gives no guarantee that a small neural network can implement that map. We will see a concrete restriction in Section 3.

## 3. Choosing a Discrepancy and a Generator

### Which discrepancy should we use?

Given a trained model, a sampler is enough to generate images. To train it, we could compare generated and real images directly using maximum mean discrepancy. Here we choose to fit the model by **maximum likelihood estimation (MLE)**. This choice gives us a reason to evaluate $p_\theta(x)$.

**Lemma 3.1 (Forward KL and maximum likelihood).** Suppose $p_0$ and $p_\theta$ are densities with respect to a common measure and the following expectations are finite. Then

$$
\arg\min_\theta D_{\mathrm{KL}}(P_0\|P_\theta)
=\arg\max_\theta\mathbb E_{X\sim P_0}[\log p_\theta(X)].
$$

*Proof.* By the definition of the Kullback–Leibler (KL) divergence,

$$
\begin{aligned}
D_{\mathrm{KL}}(P_0\|P_\theta)
&=\mathbb E_{X\sim P_0}\left[\log\frac{p_0(X)}{p_\theta(X)}\right]\\
&=\mathbb E_{X\sim P_0}[\log p_0(X)]
  -\mathbb E_{X\sim P_0}[\log p_\theta(X)].
\end{aligned}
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
\|G(z)-G(z_0)\|\le L\|z-z_0\|
\le\frac{2LR\sqrt d}{n}.
$$

Thus the image of each small cube fits inside a $D$-dimensional cube of side length $4LR\sqrt d/n$. The total volume of this cover is at most

$$
n^d\left(\frac{4LR\sqrt d}{n}\right)^D
=(4LR\sqrt d)^D n^{d-D}\longrightarrow0.
$$

Hence the image of $[-R,R]^d$ has zero volume. Taking the countable union over positive integers $R$ gives the same result for $G(\mathbb R^d)$. Each image of a closed bounded cube is compact, so the union is measurable.

By construction, $\Pr(G(Z)\in G(\mathbb R^d))=1$. If $G(Z)$ had a density, integrating it over this set of zero volume would give zero. This is a contradiction. $\square$

There are several ways to proceed. With $d=D$ and a differentiable bijection with differentiable inverse, the change-of-variables formula gives

$$
p_\theta(x)=p(G_\theta^{-1}(x))\left|\det J_{G_\theta^{-1}}(x)\right|.
$$

This leads to normalizing flows. Here we keep $d<D$ and allow more than one possible image for each $z$.

Theorem 2.1 allowed an arbitrary measurable map. Here the Lipschitz condition limits how much each small cube can expand.

## 4. A Probabilistic Latent Variable Model

Let $\eta\sim\mathcal N(0,I_D)$ be independent of $Z$. We add Gaussian noise to the output of the network,

$$
X=G_\theta(Z)+\sigma_x\eta,\qquad \sigma_x>0.
$$

Equivalently, we specify a prior and a conditional distribution,

$$
\begin{aligned}
Z&\sim\mathcal N(0,I_d),\\
X\mid Z=z&\sim\mathcal N(G_\theta(z),\sigma_x^2 I_D).
\end{aligned}
$$

We fix $\sigma_x$ throughout this note. The network takes $z$ as input and returns the conditional mean $G_\theta(z)$. We call the network the **decoder**. The weights $\theta$ are shared across all images. The mean $G_\theta(z)$ depends on the particular draw of $z$. For a given $z$, we can both draw an image and evaluate its conditional density,

$$
p_\theta(x\mid z)=
(2\pi\sigma_x^2)^{-D/2}
\exp\left(-\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}\right).
$$

The joint density is $p_\theta(x,z)=p_\theta(x\mid z)p(z)$. Since we only observe $x$, we integrate out $z$ to obtain the **marginal likelihood**,

$$
\begin{aligned}
p_\theta(x)
&=\int p_\theta(x\mid z)p(z)\,\mathrm dz\\
&=\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)].
\end{aligned}
$$

This is a mixture of Gaussian densities. It is positive everywhere, and its integral over $x$ is one. Indeed, integrating first over $x$ gives $\int 1\cdot p(z)\,\mathrm dz=1$.

<!-- figure: decoder-noise | How noise gives a curve width | A one-dimensional latent variable traces the curve (z, sin 2z). As the noise scale changes, each dot keeps its latent draw and noise vector. At zero, every dot lies on the curve. Any positive scale gives a density over the entire plane. -->

**Why is training harder than sampling?** To generate a face image, we draw one $z$ and one $\eta$. For an observed face image $x$, we do not know which $z$ generated it. Every possible $z$ contributes to its density, with a weight determined by the prior.

Our objective is now

$$
\max_\theta\frac1N\sum_{i=1}^N
\log\int p_\theta(x_i\mid z)p(z)\,\mathrm dz.
$$

For a nonlinear decoder, this integral usually has no convenient closed form. However, we know how to sample from $p(z)$. Why not use Monte Carlo?

## 5. Naive Monte Carlo Estimation

Fix one observed image $x$ and a value of $\theta$. The quantity we need is an average over the prior,

$$
p_\theta(x)=\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)].
$$

Draw $Z_1,\ldots,Z_K$ independently from the prior $p(z)$. For each draw, evaluate the conditional density of **the same observed image**. The Monte Carlo estimate of $p_\theta(x)$ is

$$
\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k).
$$

### Problem 1. Taking the logarithm

**Lemma 5.1 (Likelihood and log likelihood).** Suppose $0<p_\theta(x)<\infty$ and $p_\theta(x\mid Z)>0$ almost surely under the prior. The sample average is unbiased and converges almost surely to $p_\theta(x)$. If the log expectation is finite, then

$$
\mathbb E\!\left[
\log\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)
\right]\le\log p_\theta(x).
$$

Equality holds exactly when the sample average equals $p_\theta(x)$ almost surely.

*Proof.* Linearity of expectation gives

$$
\begin{aligned}
\mathbb E\!\left[\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right]
&=\frac1K\sum_{k=1}^K\mathbb E_{Z_k\sim p(z)}[p_\theta(x\mid Z_k)]\\
&=p_\theta(x).
\end{aligned}
$$

The strong law of large numbers applies because the summands are independent, identically distributed, nonnegative and have finite mean.

For $t>0$, the derivative of $t-1-\log t$ is $1-1/t$. The minimum is zero and occurs only at $t=1$. Apply $\log t\le t-1$ to the ratio of the sample average to the true marginal likelihood,

$$
\begin{aligned}
&\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)\right]
-\log p_\theta(x)\\
&\quad=\mathbb E\!\left[
\log\!\left(\frac1K\sum_{k=1}^K
\frac{p_\theta(x\mid Z_k)}{p_\theta(x)}\right)\right]\\
&\quad\le \mathbb E\!\left[\frac1K\sum_{k=1}^K
\frac{p_\theta(x\mid Z_k)}{p_\theta(x)}-1\right]=0.
\end{aligned}
$$

Equality requires the ratio inside the logarithm to be one almost surely. $\square$

<!-- figure: log-bias | Why the log estimate is biased | Suppose a likelihood estimate is equally likely to be 0.1 or 0.9. Averaging first puts us on the curve at 0.5. Taking logs first puts us halfway along the chord. The vertical gap measures how far the expected log estimate falls below the log of the mean. -->

How large is the bias? Expand the logarithm of the sample average about $p_\theta(x)$. The linear term has expectation zero by unbiasedness. Keeping the quadratic term gives

$$
\begin{aligned}
&\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)\right]\\
&\quad\approx\log p_\theta(x)
-\frac{\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)}
{2\,p_\theta(x)^2}.
\end{aligned}
$$

The approximation depends on the relative error. For example, if the absolute relative error is at most $a<1$, Taylor's theorem bounds the absolute remainder for each realization by

$$
\frac{1}{3(1-a)^3}
\left|\frac{\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)}{p_\theta(x)}-1\right|^3.
$$

This follows from the third derivative $2/t^3$ of $\log t$ on $[1-a,1+a]$. When the estimate is close to zero relative to $p_\theta(x)$, the logarithm can be very negative. Unbiasedness alone gives no such error control.

### Problem 2. Relative variance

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

**Theorem 5.2 (Relative variance under the prior).** For independent prior draws with $\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)^2]<\infty$,

$$
\frac{\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)}
{p_\theta(x)^2}
=\frac1K\chi^2\!\left(p_\theta(z\mid x)\,\|\,p(z)\right).
$$

Here the Pearson $\chi^2$ divergence measures variation in the posterior-to-prior density ratio.

*Proof.* Independence makes the cross covariances zero. The variance of the average is therefore

$$
\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)
=\frac1K\operatorname{Var}_{Z\sim p(z)}[p_\theta(x\mid Z)].
$$

Divide by $p_\theta(x)^2$. The ratio $p_\theta(x\mid Z)/p_\theta(x)$ has mean one under the prior. Using Bayes' rule,

$$
\begin{aligned}
\frac{\operatorname{Var}_{Z\sim p(z)}[p_\theta(x\mid Z)]}{K\,p_\theta(x)^2}
&=\frac1K\int
\left(\frac{p_\theta(x\mid z)}{p_\theta(x)}-1\right)^2p(z)\,\mathrm dz\\
&=\frac1K\int
\left(\frac{p_\theta(z\mid x)}{p(z)}-1\right)^2p(z)\,\mathrm dz.
\end{aligned}
$$

The last integral is precisely the definition of the Pearson $\chi^2$ divergence from the posterior to the prior. $\square$

A prior draw may produce a realistic smiling face while assigning a very low density to **the particular face in the observed image**, which might show a different expression or head pose. If most of the posterior mass lies in a region rarely visited by the prior, a few draws from that region account for most of the integral.

The formula tells us what matters. Doubling $K$ halves the relative variance. How large $K$ needs to be depends on **the mismatch between the prior and the posterior**.

### Problem 3. Estimating the gradient

To update $\theta$, we need the gradient of the log of the sample average. Hold the prior draws fixed as we differentiate.

**Lemma 5.3 (Normalized weights).** Suppose $p_\theta(x\mid z)>0$ is differentiable in $\theta$ and the prior is fixed. Then

$$
\begin{aligned}
&\nabla_\theta\log\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)\\
&\quad=\sum_{k=1}^K
\underbrace{\frac{p_\theta(x\mid Z_k)}
{\sum_{j=1}^K p_\theta(x\mid Z_j)}}_{\text{normalized weight}}
\,\nabla_\theta\log p_\theta(x\mid Z_k).
\end{aligned}
$$

*Proof.* Differentiate the logarithm and cancel the two factors of $1/K$,

$$
\nabla_\theta\log\!\left(\frac1K\sum_{k=1}^K p_\theta(x\mid Z_k)\right)
=\frac{\sum_{k=1}^K\nabla_\theta p_\theta(x\mid Z_k)}
{\sum_{j=1}^K p_\theta(x\mid Z_j)}.
$$

For each term in the numerator,

$$
\nabla_\theta p_\theta(x\mid Z_k)
=p_\theta(x\mid Z_k)\,\nabla_\theta\log p_\theta(x\mid Z_k).
$$

Substituting and distributing the denominator across the sum gives the result. $\square$

The gradient is a ratio of two random sums. Even when both sample averages are unbiased for their respective means, their ratio can be biased. If one draw has nearly all the weight, the estimate can depend heavily on that draw.

A useful diagnostic is the **effective sample size**. Taking the reciprocal of the sum of squared normalized weights gives

$$
\mathrm{ESS}=
\frac{\left(\sum_{k=1}^K p_\theta(x\mid Z_k)\right)^2}
{\sum_{k=1}^K p_\theta(x\mid Z_k)^2}.
$$

Expanding the numerator gives the denominator plus nonnegative cross terms, so the ESS is at least one. By Cauchy–Schwarz,

$$
\left(\sum_{k=1}^K p_\theta(x\mid Z_k)\right)^2
\le K\sum_{k=1}^K p_\theta(x\mid Z_k)^2.
$$

Thus $1\le\mathrm{ESS}\le K$. If the weight is divided equally among a subset of draws and the rest receive zero, the ESS equals the number of draws in that subset.

The ESS only describes the weights we have observed. All $K$ draws could miss an important region and still have similar weights. To understand what the gradient should be, we need to differentiate the exact marginal likelihood.

## 6. The Posterior Distribution

We first study the exact gradient. Throughout the remaining sections, densities have fixed support and are positive where we take logarithms. We assume finite expectations unless stated otherwise. Whenever we differentiate an integral, we assume the derivatives are locally bounded in the parameter by an integrable function, so that differentiation under the integral is valid.

**Theorem 6.1 (Fisher's identity).** For a fixed prior $p(z)$ and $p_\theta(x)>0$,

$$
\boxed{\nabla_\theta\log p_\theta(x)
=\mathbb E_{Z\sim p_\theta(z\mid x)}
  [\nabla_\theta\log p_\theta(x\mid Z)]}.
$$

*Proof.* Start with the derivative of the logarithm. The denominator below will be exactly the normalizing constant in Bayes' rule,

$$
\begin{aligned}
\nabla_\theta\log p_\theta(x)
&=\frac{1}{p_\theta(x)}
  \nabla_\theta\int p_\theta(x\mid z)p(z)\,\mathrm dz\\
&=\frac{1}{p_\theta(x)}
  \int p(z)\nabla_\theta p_\theta(x\mid z)\,\mathrm dz\\
&=\int \frac{p(z)p_\theta(x\mid z)}{p_\theta(x)}
  \nabla_\theta\log p_\theta(x\mid z)\,\mathrm dz\\
&=\int p_\theta(z\mid x)\nabla_\theta\log p_\theta(x\mid z)\,\mathrm dz.
\end{aligned}
$$

The second line uses the fixed prior. The third rewrites the derivative of the conditional density as in Lemma 5.3. The last uses Bayes' rule. $\square$

A small region around $z$ contributes approximately $p(z)p_\theta(x\mid z)\,\mathrm dz$ to the marginal density. Dividing by $p_\theta(x)$ gives its share of the total. The relative change in the total is the average relative change of its contributions, weighted by these shares.

This explains the normalized weights in Lemma 5.3. Bayes' rule gives

$$
\frac{p_\theta(x\mid Z_k)}{\sum_{j=1}^K p_\theta(x\mid Z_j)}
=
\frac{p_\theta(Z_k\mid x)/p(Z_k)}
{\sum_{j=1}^K p_\theta(Z_j\mid x)/p(Z_j)}.
$$

The common factor $p_\theta(x)$ cancels. By weighting the prior draws this way, we were already trying to average the conditional log-density gradients under the posterior.

This identity is special to the derivative of the log. To see what happens if we average the conditional density itself under the posterior, substitute Bayes' rule and expand the second moment,

$$
\begin{aligned}
&\mathbb E_{Z\sim p_\theta(z\mid x)}[p_\theta(x\mid Z)]\\
&\quad=\frac{\mathbb E_{Z\sim p(z)}[p_\theta(x\mid Z)^2]}{p_\theta(x)}\\
&\quad=p_\theta(x)+
\frac{\operatorname{Var}_{Z\sim p(z)}[p_\theta(x\mid Z)]}{p_\theta(x)}.
\end{aligned}
$$

Simply replacing prior draws by posterior draws in the likelihood estimate would generally overestimate $p_\theta(x)$.

### What if we could sample from the posterior?

**Corollary 6.2 (A posterior gradient estimator).** Let $Z_1,\ldots,Z_K$ be independent draws from $p_\theta(z\mid x)$ at the current $\theta$. If the conditional log-density gradient has a finite second moment, then

$$
\mathbb E\!\left[
\frac1K\sum_{k=1}^K\nabla_\theta\log p_\theta(x\mid Z_k)
\right]=\nabla_\theta\log p_\theta(x).
$$

Its covariance decreases in inverse proportion to the number of draws,

$$
\begin{aligned}
&\operatorname{Cov}\!\left(
\frac1K\sum_{k=1}^K\nabla_\theta\log p_\theta(x\mid Z_k)\right)\\
&\quad=\frac1K\operatorname{Cov}_{Z\sim p_\theta(z\mid x)}
\!\left(\nabla_\theta\log p_\theta(x\mid Z)\right).
\end{aligned}
$$

*Proof.* Theorem 6.1 gives the desired mean for each summand. Independence makes the cross covariances vanish. The covariance of the average is therefore

$$
\frac{1}{K^2}\sum_{k=1}^K
\operatorname{Cov}_{Z_k\sim p_\theta(z\mid x)}
\!\left(\nabla_\theta\log p_\theta(x\mid Z_k)\right).
$$

The $K$ terms are identical, leaving the factor $1/K$. $\square$

Notice that $p_\theta(z\mid x)$ depends on $\theta$. We have already taken the derivative in Theorem 6.1. At the current value of $\theta$, we only need to estimate the resulting expectation. We will use the same idea for the encoder gradient.

### How can we obtain these samples?

We can evaluate $p_\theta(x,z)$ at any given $z$. Normalizing it requires the marginal likelihood we are trying to compute,

$$
p_\theta(z\mid x)=\frac{p_\theta(x,z)}{\int p_\theta(x,u)\,\mathrm du}.
$$

Some Markov chain Monte Carlo methods can use the unnormalized density. Running a separate chain for each image while $\theta$ keeps changing can be expensive. We would like a fast way to propose plausible values of $z$ for each $x$.

We therefore introduce a distribution $q_\phi(z\mid x)$ that we can both sample from and evaluate. A single neural network, the **encoder**, will return its parameters for any input image. We still need to decide how to use these samples and how to learn $\phi$.

## 7. Importance Sampling

The encoder proposes values of $z$ that are plausible for the observed image. To use these draws in the marginal likelihood integral, we must account for how often the encoder visits each region.

Multiply and divide the integrand by $q_\phi(z\mid x)$ wherever the joint density is positive,

$$
\begin{aligned}
p_\theta(x)
&=\int p_\theta(x,z)\,\mathrm dz\\
&=\int \frac{p_\theta(x,z)}{q_\phi(z\mid x)}
                  q_\phi(z\mid x)\,\mathrm dz\\
&=\mathbb E_{Z\sim q_\phi(z\mid x)}
  \left[\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
\end{aligned}
$$

This change of sampling distribution is **importance sampling**. In general, we can integrate a function by dividing it by a proposal density and averaging the ratio under that proposal, provided the proposal covers the support of the integrand. Each draw contributes its conditional likelihood multiplied by a correction for drawing from the encoder instead of the prior,

$$
\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
=p_\theta(x\mid z)\frac{p(z)}{q_\phi(z\mid x)}.
$$

**Theorem 7.1 (Importance sampling for the marginal likelihood).** Suppose $q_\phi(z\mid x)>0$ wherever $p_\theta(z\mid x)>0$. For independent draws $Z_1,\ldots,Z_K$ from $q_\phi(z\mid x)$,

$$
\mathbb E\!\left[\frac1K\sum_{k=1}^K
\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right]=p_\theta(x),
$$

and the relative variance is

$$
\frac{\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K
\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right)}{p_\theta(x)^2}
=\frac1K\chi^2\!\left(p_\theta(z\mid x)\,\|\,q_\phi(z\mid x)\right).
$$

The variance is zero exactly when $q_\phi(z\mid x)=p_\theta(z\mid x)$ almost everywhere. Both sides of the variance identity may be infinite.

*Proof.* The integral above shows that each importance weight has mean $p_\theta(x)$. Linearity gives the same mean for their average. Dividing one weight by its mean and applying Bayes' rule gives

$$
\frac{p_\theta(x,z)}{p_\theta(x)\,q_\phi(z\mid x)}
=\frac{p_\theta(z\mid x)}{q_\phi(z\mid x)}.
$$

First assume the weights have a finite second moment. As in Theorem 5.2, independence divides the variance by $K$. The density ratio has mean one under the encoder, so

$$
\begin{aligned}
&\frac{\operatorname{Var}\!\left(\frac1K\sum_{k=1}^K
  \frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right)}{p_\theta(x)^2}\\
&\quad=\frac1K\int
  \left(\frac{p_\theta(z\mid x)}{q_\phi(z\mid x)}-1\right)^2
  q_\phi(z\mid x)\,\mathrm dz\\
&\quad=\frac1K\chi^2\!\left(p_\theta(z\mid x)\,\|\,q_\phi(z\mid x)\right).
\end{aligned}
$$

If a weight has infinite second moment, the squared average is at least the first squared weight divided by $K^2$, so its expectation is also infinite. The integral is then infinite by the same density ratio identity. The integral vanishes exactly when the ratio is one almost surely under the encoder. The support assumption then gives equality of the two distributions. $\square$

Choosing $q_\phi(z\mid x)=p(z)$ recovers Theorem 5.2. Choosing $q_\phi(z\mid x)=p_\theta(z\mid x)$ would give the same weight on every draw,

$$
\frac{p_\theta(x,Z)}{p_\theta(Z\mid x)}=p_\theta(x).
$$

Evaluating this weight requires the normalized posterior density. The ability to sample from the posterior alone does not supply this density.

<!-- figure: importance-weights | When one draw carries most of the weight | The posterior is standard normal. The proposal has unit variance and a movable mean. Each bar shows one draw’s share of the total weight. Move the mean to zero and all 32 shares become equal. -->

## 8. The Evidence Lower Bound

For any encoder distribution satisfying the support condition in Theorem 7.1,

$$
\log p_\theta(x)
=\log\mathbb E_{Z\sim q_\phi(z\mid x)}
\left[\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
$$

Can we maximize the right side over both $\theta$ and $\phi$? Look at the left side. For fixed $\theta$, it is constant in $\phi$. Inside the integral, the two occurrences of the encoder density cancel. This identity alone gives us no way to train the encoder.

Recall the log bias in Lemma 5.1. If we use a single importance sample, its expected log weight is a lower bound. How much do we lose by optimizing this bound?

**Theorem 8.1 (ELBO and its exact gap).** Suppose $q_\phi(z\mid x)$ and $p_\theta(z\mid x)$ are positive on the same support. Define the **evidence lower bound** (ELBO) by

$$
\mathcal L(\theta,\phi;x)=
\mathbb E_{Z\sim q_\phi(z\mid x)}
\left[\log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
$$

Then

$$
\boxed{\log p_\theta(x)-\mathcal L(\theta,\phi;x)
=D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p_\theta(z\mid x)\big)\ge0}.
$$

Equality holds if and only if the encoder distribution equals the posterior almost everywhere.

*Proof.* Factor the joint density as $p_\theta(x,z)=p_\theta(x)p_\theta(z\mid x)$. The marginal density is constant with respect to the integration variable $z$, so

$$
\begin{aligned}
\mathcal L(\theta,\phi;x)
&=\int q_\phi(z\mid x)
  \log\frac{p_\theta(x)p_\theta(z\mid x)}{q_\phi(z\mid x)}\,\mathrm dz\\
&=\log p_\theta(x)
  +\int q_\phi(z\mid x)\log\frac{p_\theta(z\mid x)}{q_\phi(z\mid x)}\,\mathrm dz\\
&=\log p_\theta(x)
  -D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\right).
\end{aligned}
$$

For the sign, apply $\log t\le t-1$ from Lemma 5.1 to the posterior-to-encoder density ratio,

$$
\begin{aligned}
&\mathbb E_{Z\sim q_\phi(z\mid x)}
\left[\log\frac{p_\theta(Z\mid x)}{q_\phi(Z\mid x)}\right]\\
&\quad\le\int\left(p_\theta(z\mid x)-q_\phi(z\mid x)\right)\,\mathrm dz=0.
\end{aligned}
$$

Equality requires the two densities to agree almost everywhere on their common support. $\square$

We now have a use for the log bias. With $\theta$ fixed, **making the bound tighter trains the encoder to approximate the posterior**. We can evaluate the integrand of the ELBO without ever computing $p_\theta(x)$.

<!-- figure: elbo-gap | Closing the ELBO gap | For one observation, fix the log evidence at −2 and the posterior at the standard normal. Adjust the Gaussian encoder. Matching the means alone leaves a gap if the spreads differ. -->

### How does the same objective train both networks?

We have seen two expressions for the ELBO. A third follows by factoring the joint density into the prior and the conditional density.

**Lemma 8.2 (Reconstruction and prior KL).** If the prior is fixed and the encoder and decoder have separate parameters, then

$$
\begin{aligned}
\mathcal L(\theta,\phi;x)
&=\mathbb E_{Z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]\\
&\quad-D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right).
\end{aligned}
$$

The decoder gradient is

$$
\nabla_\theta\mathcal L(\theta,\phi;x)
=\mathbb E_{Z\sim q_\phi(z\mid x)}[\nabla_\theta\log p_\theta(x\mid Z)].
$$

*Proof.* Factor $p_\theta(x,z)=p_\theta(x\mid z)p(z)$ inside the logarithm,

$$
\begin{aligned}
&\mathcal L(\theta,\phi;x)\\
&=\mathbb E_{Z\sim q_\phi(z\mid x)}
 \left[\log p_\theta(x\mid Z)+\log p(Z)-\log q_\phi(Z\mid x)\right]\\
&=\mathbb E_{Z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]
 -\int q_\phi(z\mid x)\log\frac{q_\phi(z\mid x)}{p(z)}\,\mathrm dz.
\end{aligned}
$$

The integral is the KL divergence from the encoder to the prior. Neither distribution depends on $\theta$. The derivative of this divergence is zero, and moving $\nabla_\theta$ inside the first expectation gives the result. $\square$

**Fix the decoder.** From Theorem 8.1, maximizing the average ELBO over $\phi$ is equivalent to minimizing

$$
\frac1N\sum_{i=1}^N
D_{\mathrm{KL}}(q_\phi(z\mid x_i)\|p_\theta(z\mid x_i)).
$$

The same encoder predicts a distribution for every image. This is called **amortized inference**. It saves us from fitting a separate set of variational parameters for every $x_i$.

**Fix the encoder.** Compare Lemma 8.2 with Fisher's identity,

$$
\begin{aligned}
\nabla_\theta\log p_\theta(x)
&=\mathbb E_{Z\sim p_\theta(z\mid x)}[\nabla_\theta\log p_\theta(x\mid Z)],\\
\nabla_\theta\mathcal L(\theta,\phi;x)
&=\mathbb E_{Z\sim q_\phi(z\mid x)}[\nabla_\theta\log p_\theta(x\mid Z)].
\end{aligned}
$$

The function being averaged is identical. Only the distribution used to average it changes. If the encoder recovers the exact posterior at the current $\theta$, the two gradients agree there. In general, maximizing the ELBO can give a different solution from MLE. As we change $\theta$, the posterior changes as well. Some posteriors are easier for our encoder family to approximate than others.

### Why should the latent variable depend on the image?

The simplest choice is $q_\phi(z\mid x)=p(z)$ for every image. The KL divergence from the encoder to the prior vanishes. We can now see what this choice costs us.

**Lemma 8.3 (Independent pairing).** Let $X\sim P_0$ have a finite second moment and draw $Z$ from $p(z)$ independently of $X$. For any decoder with a finite second moment,

$$
\begin{aligned}
\mathbb E\|X-G_\theta(Z)\|^2
&=\mathbb E\|X-\mathbb E[X]\|^2\\
&\quad+\mathbb E\|\mathbb E[X]-G_\theta(Z)\|^2.
\end{aligned}
$$

Thus a decoder that can output the constant $\mathbb E[X]$ minimizes this expected squared error by doing so almost surely.

*Proof.* Add and subtract $\mathbb E[X]$ inside the squared norm. The cross term is

$$
\begin{aligned}
&2\mathbb E[(X-\mathbb E[X])^\top(\mathbb E[X]-G_\theta(Z))]\\
&\quad=2\mathbb E[X-\mathbb E[X]]^\top\mathbb E[\mathbb E[X]-G_\theta(Z)]\\
&\quad=0.
\end{aligned}
$$

The first equality follows from independence. The first squared term in the claim is fixed, and the second is nonnegative. Its minimum is zero exactly when $G_\theta(Z)=\mathbb E[X]$ almost surely. $\square$

For our Gaussian decoder, maximizing $\log p_\theta(x\mid z)$ is equivalent to minimizing the squared error for that pair. When $K=1$, naive prior sampling pairs each face image with an unrelated $z$. Over repeated draws, every $z$ faces the same distribution of target face images. Under squared error, the best prediction is the pixelwise mean face under the data distribution.

This argument concerns $\mathbb E_{X\sim P_0}\mathbb E_{Z\sim p(z)}[\log p_\theta(X\mid Z)]$. In maximum likelihood, the expectation over $Z$ is inside the logarithm. Lemma 8.3 does not imply that maximum likelihood favors the average face.

This explains why the encoder matters. Once $Z$ is drawn conditionally on $X$, different values of $z$ can be associated with different images. The independence step in the proof no longer applies in general.

**Which KL are we minimizing?** The gap to the log likelihood compares the encoder with the posterior,

$$
D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\right).
$$

The penalty in the reconstruction formula compares the encoder with the prior,

$$
D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right).
$$

We can compute the latter. Minimizing it alone would remove the dependence on $x$ that we just introduced.

The relative variance of the importance weights involves a third quantity, $\chi^2(p_\theta(z\mid x)\|q_\phi(z\mid x))$. Like the ELBO gap, it vanishes when the encoder equals the posterior. With a restricted encoder family, minimizing one need not minimize the other.

## 9. Stochastic Gradient Estimation

For the decoder, we sample from $q_\phi(z\mid x)$ and differentiate with respect to $\theta$. For the encoder, changing $\phi$ also changes which values of $z$ we are likely to sample. How do we account for this change?

### Differentiate the density

Consider a general function $f_\phi(x,z)$ evaluated at a draw from the encoder. For a fixed image $x$,

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]
=\int f_\phi(x,z)q_\phi(z\mid x)\,\mathrm dz.
$$

Changing $\phi$ can change both the value assigned to each $z$ and the probability assigned to its neighborhood. The product rule keeps track of both.

**Theorem 9.1 (Score function identity).** Under the regularity conditions in Section 6,

$$
\begin{aligned}
&\nabla_\phi\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]\\
&\quad=\mathbb E_{Z\sim q_\phi(z\mid x)}
  \left[\nabla_\phi f_\phi(x,Z)\right]\\
&\qquad+\mathbb E_{Z\sim q_\phi(z\mid x)}
  \left[f_\phi(x,Z)\nabla_\phi\log q_\phi(Z\mid x)\right].
\end{aligned}
$$

Both derivatives inside the expectations hold the sampled value fixed. The gradient $\nabla_\phi\log q_\phi(z\mid x)$ is the **score** of the encoder density.

*Proof.* Differentiate the product inside the integral,

$$
\begin{aligned}
&\nabla_\phi\int f_\phi(x,z)q_\phi(z\mid x)\,\mathrm dz\\
&\quad=\int q_\phi(z\mid x)\nabla_\phi f_\phi(x,z)\,\mathrm dz\\
&\qquad+\int f_\phi(x,z)\nabla_\phi q_\phi(z\mid x)\,\mathrm dz.
\end{aligned}
$$

In the second integral, use

$$
\nabla_\phi q_\phi(z\mid x)=q_\phi(z\mid x)\nabla_\phi\log q_\phi(z\mid x).
$$

Both integrals are now expectations under the encoder. $\square$

If the function has no explicit dependence on $\phi$, the first term vanishes. We obtain

$$
\begin{aligned}
&\nabla_\phi\mathbb E_{Z\sim q_\phi(z\mid x)}[f(x,Z)]\\
&\quad=\mathbb E_{Z\sim q_\phi(z\mid x)}
 \left[f(x,Z)\nabla_\phi\log q_\phi(Z\mid x)\right].
\end{aligned}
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
=-\nabla_\phi\log q_\phi(z\mid x).
$$

It is tempting to differentiate only this term. What gradient would we get on average?

**Lemma 9.2 (Mean of the score).** Under the conditions of Theorem 9.1,

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}
[\nabla_\phi\log q_\phi(Z\mid x)]=0.
$$

*Proof.* Using the definition of the score and normalization of the density,

$$
\begin{aligned}
&\mathbb E_{Z\sim q_\phi(z\mid x)}[\nabla_\phi\log q_\phi(Z\mid x)]\\
&\quad=\int q_\phi(z\mid x)\frac{\nabla_\phi q_\phi(z\mid x)}{q_\phi(z\mid x)}\,\mathrm dz\\
&\quad=\nabla_\phi\int q_\phi(z\mid x)\,\mathrm dz
=\nabla_\phi 1=0.
\end{aligned}
$$

The second line uses the fixed support and differentiation under the integral. $\square$

Thus differentiating only the explicit dependence gives zero in expectation. The second term of Theorem 9.1 supplies the encoder gradient,

$$
\begin{aligned}
&\nabla_\phi\mathcal L(\theta,\phi;x)\\
&=\mathbb E_{Z\sim q_\phi(z\mid x)}\!\left[
 \log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}
 \nabla_\phi\log q_\phi(Z\mid x)\right]\\
&=\mathbb E_{Z\sim q_\phi(z\mid x)}\!\left[
 \left(\log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}-b(x)\right)
 \nabla_\phi\log q_\phi(Z\mid x)\right].
\end{aligned}
$$

The last equality holds for any baseline $b(x)$ independent of the draw. Its product with the score has mean zero by Lemma 9.2. A baseline can help reduce variance.

When nonzero, the score points in the direction of steepest increase of the log density at the sampled $z$. In gradient ascent, a draw whose log importance weight exceeds the baseline contributes an update in that direction. This works even when the log importance weight cannot be differentiated with respect to $z$.

Our decoder is a differentiable network. It can tell us how the reconstruction would change if we moved $z$ slightly. Can we use this local derivative?

### Differentiate the sampled value

Recall Section 2. We can transform a simple source of randomness to draw a sample. Suppose $\epsilon$ has a fixed density independent of $\phi$ and

$$
Z=T_\phi(x,\epsilon)\sim q_\phi(z\mid x).
$$

If we hold $\epsilon$ fixed and change $\phi$, the sampled value $T_\phi(x,\epsilon)$ can move. This is the **reparameterization trick**.

**Theorem 9.3 (Pathwise gradient).** Suppose the chain rule applies almost surely to the composition of the sampling transformation and the function being averaged, and we may differentiate under the expectation over $\epsilon$. Then

$$
\begin{aligned}
&\nabla_\phi\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]\\
&=\mathbb E_\epsilon\!\left[
 \left.\nabla_\phi f_\phi(x,z)\right|_{z=T_\phi(x,\epsilon)}
 \right]\\
&\quad+\mathbb E_\epsilon\!\left[
 \left(\frac{\partial T_\phi(x,\epsilon)}{\partial\phi}\right)^{\!\top}
 \left.\nabla_z f_\phi(x,z)\right|_{z=T_\phi(x,\epsilon)}
 \right].
\end{aligned}
$$

We use column gradients. The derivative in the first term holds $z$ fixed. The second propagates the derivative through the sampled value using the Jacobian of the transformation.

*Proof.* The sampling transformation gives

$$
\mathbb E_{Z\sim q_\phi(z\mid x)}[f_\phi(x,Z)]
=\mathbb E_\epsilon[f_\phi(x,T_\phi(x,\epsilon))].
$$

The distribution of $\epsilon$ is fixed. Move the derivative inside the expectation on the right. For each component $\phi_j$, the chain rule gives

$$
\begin{aligned}
&\frac{\mathrm d}{\mathrm d\phi_j}f_\phi(x,T_\phi(x,\epsilon))\\
&=\left.\frac{\partial f_\phi(x,z)}{\partial\phi_j}\right|_{z=T_\phi(x,\epsilon)}\\
&\quad+\sum_{a=1}^d
 \left.\frac{\partial f_\phi(x,z)}{\partial z_a}\right|_{z=T_\phi(x,\epsilon)}
 \frac{\partial T_{\phi,a}(x,\epsilon)}{\partial\phi_j}.
\end{aligned}
$$

Stacking the components and averaging over $\epsilon$ proves the formula. $\square$

The two gradient identities describe the same change in an expectation. In Theorem 9.1, we hold a location $z$ fixed and track how its density changes. In Theorem 9.3, we hold the random input $\epsilon$ fixed and track how its output moves. Both include the explicit dependence of the integrand on $\phi$.

Theorem 2.1 only guaranteed a measurable transformation. Here we also need **a transformation through which we can differentiate**. For a Gaussian encoder, the second construction is particularly simple. We can then use ordinary backpropagation through the decoder and the sampled $z$.

## 10. The Gaussian VAE

For each input $x$, the encoder returns a mean vector $\mu_\phi(x)$ and a log variance vector $\log\sigma_\phi^2(x)$. These are the two outputs called `mu` and `logvar` in Section 11. Each log variance can take any real value. Exponentiating gives a positive variance for each latent coordinate,

$$
q_\phi(z\mid x)=
\mathcal N\!\left(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x))\right).
$$

The standard deviation vector $\sigma_\phi(x)$ is the exponential of half the log variance vector. All these operations act coordinate by coordinate.

**Lemma 10.1 (Gaussian reparameterization).** Draw $\epsilon\sim\mathcal N(0,I_d)$. With $\odot$ denoting elementwise multiplication,

$$
Z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon
\quad\Longrightarrow\quad Z\sim q_\phi(z\mid x).
$$

*Proof.* For each coordinate $j$ and real $t$,

$$
\begin{aligned}
\Pr(Z_j\le t\mid x)
&=\Pr\!\left(\epsilon_j\le\frac{t-\mu_{\phi,j}(x)}{\sigma_{\phi,j}(x)}\right)\\
&=\Phi\!\left(\frac{t-\mu_{\phi,j}(x)}{\sigma_{\phi,j}(x)}\right).
\end{aligned}
$$

This is the distribution function of $\mathcal N(\mu_{\phi,j}(x),\sigma_{\phi,j}^2(x))$. Conditional on $x$, each coordinate uses its own independent $\epsilon_j$. Their joint law is the stated diagonal Gaussian. $\square$

<!-- figure: fixed-noise | One draw, two ways to move it | The dashed line connects zero to the mean. Follow the highlighted draw as you move the sliders. Increasing the mean shifts every point equally. Increasing the standard deviation pushes points away from the mean, with the largest changes at the extremes. -->

**Lemma 10.2 (KL to the standard normal).** For this encoder and the standard normal prior,

$$
\begin{aligned}
&D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right)\\
&\quad=\frac12\sum_{j=1}^d\left[
\mu_{\phi,j}(x)^2+\sigma_{\phi,j}^2(x)-1-\log\sigma_{\phi,j}^2(x)\right].
\end{aligned}
$$

*Proof.* Both densities factor over coordinates. Taking the logarithm of their ratio cancels the common factors of $2\pi$ and gives

$$
\log\frac{q_\phi(z\mid x)}{p(z)}
=\frac12\sum_{j=1}^d
\left[z_j^2-\log\sigma_{\phi,j}^2(x)
-\frac{(z_j-\mu_{\phi,j}(x))^2}{\sigma_{\phi,j}^2(x)}\right].
$$

Under the encoder distribution,

$$
\begin{aligned}
\mathbb E_{Z\sim q_\phi(z\mid x)}[Z_j^2]
&=\sigma_{\phi,j}^2(x)+\mu_{\phi,j}(x)^2,\\
\mathbb E_{Z\sim q_\phi(z\mid x)}\!\left[
\frac{(Z_j-\mu_{\phi,j}(x))^2}{\sigma_{\phi,j}^2(x)}
\right]&=1.
\end{aligned}
$$

Taking the expectation of the log ratio and substituting both moments proves the formula. $\square$

If an encoder variance approaches zero, the term $-\tfrac12\log\sigma_{\phi,j}^2(x)$ diverges. The KL term makes an arbitrarily precise continuous code expensive.

### The loss for one image

For the Gaussian decoder, the reconstruction cost is the squared distance from the input to the decoder mean, divided by twice the observation variance.

**Theorem 10.3 (Negative ELBO for the Gaussian VAE).** Under the models in Sections 4 and 10, draw $\epsilon\sim\mathcal N(0,I_d)$. Then

$$
\begin{aligned}
&-\mathcal L(\theta,\phi;x)\\
&=\mathbb E_{\epsilon\sim\mathcal N(0,I_d)}
\left[\frac{\|x-G_\theta(\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon)\|^2}
{2\sigma_x^2}\right]\\
&\quad+\frac12\sum_{j=1}^d\left[
\mu_{\phi,j}(x)^2+\sigma_{\phi,j}^2(x)-1-\log\sigma_{\phi,j}^2(x)
\right]\\
&\quad+\frac D2\log(2\pi\sigma_x^2).
\end{aligned}
$$

Replacing the expectation by one fresh draw gives **an unbiased estimate of the negative ELBO** and, under the conditions of Theorem 9.3, an unbiased stochastic gradient of that objective.

*Proof.* Taking the negative logarithm of the conditional Gaussian density yields

$$
-\log p_\theta(x\mid z)
=\frac D2\log(2\pi\sigma_x^2)+\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}.
$$

By Lemma 8.2, the negative ELBO is the expectation of this quantity under $q_\phi(z\mid x)$ plus the KL divergence from the encoder to the prior. Lemma 10.1 converts the expectation to one over Gaussian noise, and Lemma 10.2 evaluates the KL exactly.

For fixed inputs and parameters, only the squared error depends on the draw. The distribution of $\epsilon$ is fixed. Theorem 9.3 allows us to move the encoder derivative inside the expectation, including the path through the sample. The conditions in Section 6 allow the same exchange for the decoder derivative. Adding the gradients of the deterministic terms proves the gradient claim. $\square$

**What reaches the encoder?** Fix one draw of $\epsilon$ and evaluate all derivatives below at $z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$. The one-draw loss has the following derivative with respect to the mean output,

$$
\frac{\partial\,\text{loss}}{\partial\mu_{\phi,j}(x)}
=\frac{\partial}{\partial z_j}
\left[\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}\right]
+\mu_{\phi,j}(x).
$$

For the log variance output the derivative is

$$
\begin{aligned}
&\frac{\partial\,\text{loss}}{\partial\log\sigma_{\phi,j}^2(x)}\\
&=\frac{\sigma_{\phi,j}(x)\epsilon_j}{2}
\frac{\partial}{\partial z_j}
\left[\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}\right]
+\frac{\sigma_{\phi,j}^2(x)-1}{2}.
\end{aligned}
$$

Indeed, the sampled coordinate changes at rate one with respect to the mean and at rate $\sigma_{\phi,j}(x)\epsilon_j/2$ with respect to the log variance. Both encoder outputs receive a reconstruction gradient. Treating the sample as a constant would drop the first term in each derivative.

## 11. Training and Sampling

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

Averaging over all pixels in the reconstruction term alone divides it by $D$ and changes the relative weight of the KL term. The reduction in the code follows Theorem 10.3.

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

## 12. What Did We Estimate?

Return to one observed face image $x$. At the beginning, we wanted to evaluate $\log p_\theta(x)$. By the end, one draw from the encoder was enough for a stochastic update. What changed?

Draw $Z_1,\ldots,Z_K$ independently from $q_\phi(z\mid x)$. Compare three operations on the same samples.

**Lemma 12.1 (Where we put the logarithm).** Assume the expectations are finite. Averaging the importance weights estimates the marginal likelihood,

$$
\mathbb E\!\left[\frac1K\sum_{k=1}^K
\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right]=p_\theta(x).
$$

Averaging the log weights estimates the ELBO. Taking the logarithm after averaging the weights gives a bound at least as tight in expectation,

$$
\begin{aligned}
\mathcal L(\theta,\phi;x)
&=\mathbb E\!\left[\frac1K\sum_{k=1}^K
\log\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right]\\
&\le\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K
\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right)\right]\\
&\le\log p_\theta(x).
\end{aligned}
$$

*Proof.* Theorem 7.1 gives the expectation of the average weight. By Theorem 8.1, each log weight has expectation $\mathcal L(\theta,\phi;x)$, so their average has that same expectation.

For the first inequality, apply concavity of the logarithm to the $K$ positive weights for each realized set of samples,

$$
\frac1K\sum_{k=1}^K\log\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}
\le \log\!\left(\frac1K\sum_{k=1}^K\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right).
$$

Take expectations on both sides. For the second inequality, apply concavity again, this time across independent repetitions of the sampling experiment,

$$
\begin{aligned}
&\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K
\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right)\right]\\
&\quad\le\log\mathbb E\!\left[\frac1K\sum_{k=1}^K
\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)}\right]\\
&\quad=\log p_\theta(x).
\end{aligned}
$$

The final equality uses Theorem 7.1. $\square$

With $K=1$, the average of the logs and the log of the average coincide. An individual log weight can exceed $\log p_\theta(x)$. The lower bound is a statement about its expectation. With more samples, averaging log weights still estimates the same ELBO. Taking the log after averaging weights generally gives a different objective in expectation.

The code in Section 11 takes one more step. It evaluates the KL divergence from the encoder to the prior analytically and samples only the reconstruction term. It gives an unbiased gradient of the negative ELBO. The gap between the ELBO and the log likelihood is exactly the KL divergence from the encoder to the posterior in Theorem 8.1.

We introduced $Z$ to make sampling easy. We introduced $q_\phi(z\mid x)$ once we had to explain an observed image. Finally, we introduced $\epsilon$ to differentiate through a draw from $q_\phi(z\mid x)$. At generation time we draw $Z$ from the prior and $\eta$ for the observation noise. The encoder noise $\epsilon$ is no longer needed.

### Three ways to read the ELBO

For a fixed image $x$, the following three expressions are equal. Each answers a different question.

**How did we obtain the objective?** Change the distribution used for Monte Carlo integration and take the expected log weight,

$$
\mathcal L(\theta,\phi;x)
=\mathbb E_{Z\sim q_\phi(z\mid x)}
\left[\log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
$$

**What does the encoder learn?** With $\theta$ fixed, tightening the bound fits the posterior,

$$
\mathcal L(\theta,\phi;x)
=\log p_\theta(x)
-D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p_\theta(z\mid x)\big).
$$

**What do we compute in practice?** Evaluate a conditional log likelihood and a divergence to a known prior,

$$
\mathcal L(\theta,\phi;x)
=\mathbb E_{Z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]
-D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p(z)\big).
$$

The second expression contains the two quantities we found difficult to evaluate, $p_\theta(x)$ and $p_\theta(z\mid x)$. In the third expression, both have disappeared. This is why we can train the model.

The name **variational autoencoder** now makes sense. During training, the encoder maps an image to a distribution over latent codes and the decoder reconstructs the image from a sampled code. This gives the autoencoder structure. **We learn the encoder by optimizing over a family of approximate posteriors.** This is the variational part.

### Further reading

- Olav Kallenberg (2021). [Foundations of Modern Probability](https://doi.org/10.1007/978-3-030-61871-1), 3rd ed., Lemma 4.22. Theorem 2.1 is the special case with a single target distribution.
- Olivier Cappé, Eric Moulines and Tobias Rydén (2005). [Inference in Hidden Markov Models](https://people.bordeaux.inria.fr/pierre.delmoral/hmm-cappe-moulines-ryden.pdf), Chapter 5. See the discussion of Fisher's identity for latent variable models.
- Diederik P. Kingma and Max Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), Sections 2.2–2.4 and Appendix B. These sections derive the stochastic variational objective, the reparameterization trick and the Gaussian KL.
- Yuri Burda, Roger Grosse and Ruslan Salakhutdinov (2016). [Importance Weighted Autoencoders](https://arxiv.org/abs/1509.00519), Section 3. The expected log of the average importance weight in Lemma 12.1 is the importance-weighted bound.
