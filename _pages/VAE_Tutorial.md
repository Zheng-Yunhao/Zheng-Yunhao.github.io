# Variational Autoencoder

## 1. Problem Formulation

Consider a dataset consisting of $N$ i.i.d. samples

$$
\mathcal D=\{x_i\}_{i=1}^N,\qquad
X_i\overset{\mathrm{i.i.d.}}{\sim}P_0,
$$

where $P_0$ is the true but unknown distribution. For image generation, let

$$
x\in\mathcal X\subseteq\mathbb R^{H\times W\times C},
\qquad D=HWC.
$$

We write $x_i$ for a realization of $X_i$. We will also write an image as a vector in $\mathbb R^D$. Our goal is to learn a parametric model $P_\theta$ with the following two properties.

1. **Distribution matching.** We want $P_\theta\approx P_0$. Given a discrepancy $\Delta$, we can write the population objective as
   $$
   \theta^*\in\arg\min_{\theta\in\Theta}\Delta(P_0,P_\theta).
   $$

2. **Efficient sampling.** Once we have learned $\theta$, we would like to generate new images efficiently,
   $$
   X_{\mathrm{new}}\sim P_\theta.
   $$

Suppose we have a collection of intraoral photographs. Generating a new photograph and evaluating the density of a particular photograph are two different tasks. A model may make one of them easy while the other remains difficult.

We will start with sampling. By Section 4, we will have a model that can generate a new image given $\theta$. The main difficulty is learning $\theta$ from the images we have. We will see how this difficulty leads us to a variational autoencoder (VAE).

**Notation.** We use $P$ for a distribution and $p$ for its density or probability mass function when it exists. We use $d$ for the dimension of the latent variable, $D$ for the dimension of an image, and $K$ for the number of Monte Carlo samples per image.

## 2. How to Sample from a Distribution

A deterministic algorithm given the same input always returns the same output. To sample from a nondegenerate distribution, we need a source of randomness. How simple can this source be?

**Theorem 2.1 (Randomization lemma).** Let $P_0$ be a probability measure on a standard Borel space $\mathcal X$. There exists a measurable map $G:[0,1]\to\mathcal X$ such that

$$
U\sim\mathcal U(0,1)\quad\Longrightarrow\quad G(U)\sim P_0.
$$

*Proof.* We first consider a distribution $\nu$ on $[0,1]$. Let $F(t)=\nu([0,t])$. We want the event $G(U)\le t$ to have probability $F(t)$. We already know an event with exactly this probability, namely $U\le F(t)$.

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

### A Gaussian latent variable

**Corollary 2.2 (Gaussian source).** For any integer $d\ge1$, there exists a measurable map $G^*:\mathbb R^d\to\mathcal X$ such that

$$
Z\sim\mathcal N(0,I_d)\quad\Longrightarrow\quad G^*(Z)\sim P_0.
$$

*Proof.* Let $\Phi$ be the standard normal distribution function. Since $Z_1\sim\mathcal N(0,1)$, for $0<u<1$ we have

$$
\Pr(\Phi(Z_1)\le u)
=\Pr(Z_1\le\Phi^{-1}(u))
=\Phi(\Phi^{-1}(u))=u.
$$

Hence $\Phi(Z_1)\sim\mathcal U(0,1)$. Taking $G^*(z)=G(\Phi(z_1))$ in Theorem 2.1 gives the desired result. $\square$

We can therefore start with a distribution that is easy to sample from and learn a transformation. We usually model this transformation by a neural network $G_\theta$,

$$
Z\sim P_Z=\mathcal N(0,I_d),\qquad X=G_\theta(Z).
$$

Since we use $Z$ to generate an image and only observe the image in $\mathcal D$, we call it a **latent variable**.

The map $G_\theta$ induces a distribution on images,

$$
P_\theta=(G_\theta)_\# P_Z.
$$

This is the **pushforward distribution** of $P_Z$ under $G_\theta$. By definition, for any measurable set of images $A$,

$$
P_\theta(A)
=\Pr(G_\theta(Z)\in A)
=P_Z\big(\{z\mid G_\theta(z)\in A\}\big).
$$

Our original objective becomes

$$
\theta^*\in\arg\min_{\theta\in\Theta}
\Delta\big(P_0,(G_\theta)_\#P_Z\big).
$$

Two points are worth mentioning. First, the map need not be unique. Since $Z$ and $-Z$ have the same distribution, $G_\theta(Z)$ and $G_\theta(-Z)$ also have the same distribution.

Second, the proof used only one Gaussian coordinate. Why would we ever use $d=128$? The proof allows any measurable map. It gives no guarantee that a small neural network can implement that map. We will see a concrete restriction in Section 3.

## 3. Choosing a Discrepancy and a Generator

### Which discrepancy should we use?

Given a trained model, a sampler is enough to generate images. To train it, we could compare generated and real images directly using maximum mean discrepancy. Here we choose to fit the model by **maximum likelihood estimation (MLE)**. This choice gives us a reason to evaluate $p_\theta(x)$.

**Lemma 3.1 (Forward KL and maximum likelihood).** Suppose $p_0$ and $p_\theta$ are densities with respect to a common measure and the following expectations are finite. Then

$$
\arg\min_\theta D_{\mathrm{KL}}(P_0\|P_\theta)
=\arg\max_\theta\mathbb E_{P_0}[\log p_\theta(X)].
$$

*Proof.* By the definition of the Kullback–Leibler (KL) divergence,

$$
\begin{aligned}
D_{\mathrm{KL}}(P_0\|P_\theta)
&=\mathbb E_{P_0}\left[\log\frac{p_0(X)}{p_\theta(X)}\right]\\
&=\mathbb E_{P_0}[\log p_0(X)]
  -\mathbb E_{P_0}[\log p_\theta(X)].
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

If we reverse the KL, the term $\mathbb E_{P_\theta}[\log p_0(X)]$ depends on $\theta$. We cannot drop it, and our dataset does not tell us how to evaluate $p_0$ at a generated image.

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

Hence the image of $[-R,R]^d$ has zero volume. Taking the countable union over positive integers $R$ gives the same result for $S=G(\mathbb R^d)$. Each image of a closed bounded cube is compact, so $S$ is measurable.

By construction, $\Pr(G(Z)\in S)=1$. If $G(Z)$ had a density, integrating it over $S$ would give zero. This is a contradiction. $\square$

There are several ways to proceed. With $d=D$ and a differentiable bijection with differentiable inverse, the change-of-variables formula gives

$$
p_\theta(x)=p_Z(G_\theta^{-1}(x))\left|\det J_{G_\theta^{-1}}(x)\right|.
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
Z&\sim p(z)=\mathcal N(0,I_d),\\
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
&=\mathbb E_{p(z)}[p_\theta(x\mid Z)].
\end{aligned}
$$

This is a mixture of Gaussian densities. It is positive everywhere, and its integral over $x$ is one. Indeed, integrating first over $x$ gives $\int 1\cdot p(z)\,\mathrm dz=1$.

**Why is training harder than sampling?** To generate a photograph, we draw one $z$ and one $\eta$. For an observed photograph $x$, we do not know which $z$ generated it. Every possible $z$ contributes to its density, with a weight determined by the prior.

Our objective is now

$$
\max_\theta\frac1N\sum_{i=1}^N
\log\int p_\theta(x_i\mid z)p(z)\,\mathrm dz.
$$

For a nonlinear decoder, this integral usually has no convenient closed form. However, we know how to sample from $p(z)$. Why not use Monte Carlo?

## 5. Naive Monte Carlo Estimation

Fix one observed image $x$ and a value of $\theta$. To simplify the notation, let

$$
h(z)=p_\theta(x\mid z),\qquad
m=p_\theta(x)=\mathbb E_{p(z)}[h(Z)].
$$

Draw $Z_1,\ldots,Z_K$ independently from $p(z)$ and define

$$
\hat m_K=\hat p_{\theta,K}(x)=\frac1K\sum_{k=1}^K h(Z_k).
$$

### Problem 1. Taking the logarithm

**Lemma 5.1 (Likelihood and log likelihood).** For $0<m<\infty$ and $h>0$, $\hat m_K$ is unbiased and converges almost surely to $m$. If the log expectation is finite, then

$$
\mathbb E[\log\hat m_K]\le\log m,
$$

with equality if and only if $\hat m_K=m$ almost surely.

*Proof.* Linearity gives $\mathbb E[\hat m_K]=K^{-1}\sum_k\mathbb E[h(Z_k)]=m$. The strong law of large numbers applies since the draws are i.i.d. and $\mathbb E|h(Z)|=m<\infty$.

For $t>0$, let $a(t)=t-1-\log t$. Its derivative $1-1/t$ is negative for $t<1$ and positive for $t>1$. Hence $a(t)\ge a(1)=0$, with equality only at $t=1$. Applying this inequality to $t=\hat m_K/m$ gives the log case of Jensen's inequality,

$$
\mathbb E[\log\hat m_K]-\log m
\le\mathbb E\left[\frac{\hat m_K}{m}-1\right]=0.
$$

Equality requires $a(\hat m_K/m)=0$ almost surely, which proves the last claim. $\square$

How large is the bias? Write $r=(\hat m_K-m)/m$. Since $\mathbb E[r]=0$, a second-order expansion gives

$$
\begin{aligned}
\log\hat m_K&=\log m+r-\tfrac12 r^2+R_3,\\
\mathbb E[\log\hat m_K]&=\log m-
\frac{\operatorname{Var}(\hat m_K)}{2m^2}+\mathbb E[R_3].
\end{aligned}
$$

Here $\mathbb E[r^2]=\operatorname{Var}(\hat m_K)/m^2$. Dropping the remainder gives a useful approximation for small relative errors. In fact, the third derivative of $\log(1+r)$ is $2/(1+r)^3$, so $|r|\le a<1$ implies $|R_3|\le |r|^3/[3(1-a)^3]$. Near $r=-1$, the log can be very negative. Unbiasedness alone gives no such error control.

### Problem 2. Relative variance

The density of a particular image can be very small. An absolute error of $10^{-8}$ tells us little unless we know the scale of $m$. We therefore study $\operatorname{Var}(\hat m_K)/m^2$.

At this point, the **posterior distribution** appears naturally. By Bayes' rule,

$$
\pi(z)=p_\theta(z\mid x)=\frac{p(z)h(z)}{m},
\qquad
\frac{h(z)}{m}=\frac{\pi(z)}{p(z)}.
$$

The left side asks how well $z$ explains $x$ relative to an average prior draw. The right side tells us how much observing $x$ changes the density at $z$. For a set $A$, the posterior mass $\int_A\pi(z)\,\mathrm dz$ is the fraction of the integral for $m$ contributed by $A$.

**Theorem 5.2 (Relative variance under the prior).** For independent prior draws with $\mathbb E_p[h(Z)^2]<\infty$,

$$
\boxed{\frac{\operatorname{Var}(\hat m_K)}{m^2}
=\frac1K\chi^2(\pi\|p)}
$$

where $\chi^2(\pi\|p)=\int(\pi(z)/p(z)-1)^2p(z)\,\mathrm dz$ is the Pearson $\chi^2$ divergence. Here $p$ denotes the prior.

*Proof.* Independence makes the cross covariances zero. Hence

$$
\operatorname{Var}(\hat m_K)
=\frac1{K^2}\sum_{k=1}^K\operatorname{Var}_p(h(Z_k))
=\frac1K\operatorname{Var}_p(h(Z)).
$$

Divide both sides by $m^2$. Since $\mathbb E_p[h(Z)/m]=1$, we obtain

$$
\begin{aligned}
\frac{\operatorname{Var}(\hat m_K)}{m^2}
&=\frac1K\mathbb E_p\left[\left(\frac{h(Z)}{m}-1\right)^2\right]\\
&=\frac1K\int\left(\frac{\pi(z)}{p(z)}-1\right)^2p(z)\,\mathrm dz.
\end{aligned}
$$

The last integral is $\chi^2(\pi\|p)$. $\square$

A prior draw may generate a realistic photograph and still give a very small likelihood for **this particular photograph**. If most of the posterior mass lies in a region rarely visited by the prior, a few draws from that region account for most of the integral.

The formula tells us what matters. Doubling $K$ halves the relative variance. How large $K$ needs to be depends on **the mismatch between the prior and the posterior**.

### Problem 3. Estimating the gradient

To update $\theta$, we need a gradient. For a fixed set of prior draws, define

$$
\hat\ell_K(\theta)=\log\hat m_K,\qquad
s_\theta(z)=\nabla_\theta\log p_\theta(x\mid z).
$$

**Lemma 5.3 (Normalized weights).** Suppose $h(z)>0$ is differentiable in $\theta$ and the prior is fixed. Then

$$
\nabla_\theta\hat\ell_K(\theta)
=\sum_{k=1}^K w_k s_\theta(Z_k),\qquad
w_k=\frac{h(Z_k)}{\sum_{j=1}^K h(Z_j)}.
$$

*Proof.* The prior draws can be held fixed when differentiating. First use the derivative of the logarithm, then use $\nabla_\theta h=h\nabla_\theta\log h$,

$$
\begin{aligned}
\nabla_\theta\hat\ell_K(\theta)
&=\frac{K^{-1}\sum_k\nabla_\theta h(Z_k)}
        {K^{-1}\sum_j h(Z_j)}\\
&=\frac{\sum_k h(Z_k)\nabla_\theta\log h(Z_k)}
        {\sum_j h(Z_j)}
=\sum_k w_k s_\theta(Z_k).
\end{aligned}
$$

This proves the identity. $\square$

The gradient is a ratio of two random sums. Even when both sample averages are unbiased for their respective means, their ratio can be biased. Moreover, if one draw has nearly all the weight, the estimate can depend heavily on that draw.

A useful diagnostic is the **effective sample size** of the weights,

$$
\mathrm{ESS}=\frac1{\sum_{k=1}^K w_k^2}.
$$

Since $0\le w_k\le1$ and $\sum_k w_k=1$, we have $\sum_k w_k^2\le1$. Also,

$$
0\le\sum_k(w_k-1/K)^2=\sum_k w_k^2-1/K.
$$

Thus $1\le\mathrm{ESS}\le K$. If $M$ draws have equal weights $1/M$ and all others have zero weight, the ESS is exactly $M$.

The ESS only describes the weights we have observed. All $K$ draws could miss an important region and still have similar weights. To understand what the gradient should be, we need to differentiate the exact marginal likelihood.

## 6. The Posterior Distribution

We first study the exact gradient. Throughout the remaining sections, densities have fixed support and are positive where we take logarithms. We assume finite expectations unless stated otherwise. Whenever we differentiate an integral, we assume the derivatives are locally bounded in the parameter by an integrable function, so that differentiation under the integral is valid.

**Theorem 6.1 (Fisher's identity).** For a fixed prior $p(z)$ and $p_\theta(x)>0$,

$$
\boxed{\nabla_\theta\log p_\theta(x)
=\mathbb E_{p_\theta(z\mid x)}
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
&=\int p_\theta(z\mid x)s_\theta(z)\,\mathrm dz.
\end{aligned}
$$

The second line uses the fixed prior. The third uses $\nabla h=h\nabla\log h$. The last uses Bayes' rule. $\square$

The posterior weight has a simple interpretation. A small region around $z$ contributes approximately $p(z)h(z)\,\mathrm dz$ to the marginal density. Dividing by $m$ gives its share of the total. The relative change in the total is the average relative change of its contributions, weighted by these shares.

We can now interpret the weights in Lemma 5.3. Since $h(z)=m\pi(z)/p(z)$, normalizing the $h(Z_k)$ gives exactly the same weights as normalizing the ratios $\pi(Z_k)/p(Z_k)$. We were already trying to average the scores under the posterior.

This identity is special to the derivative of the log. For example, taking the posterior average of the likelihood itself gives

$$
\mathbb E_\pi[h(Z)]
=\frac{\mathbb E_p[h(Z)^2]}{m}
=m+\frac{\operatorname{Var}_p(h(Z))}{m}.
$$

Here we substituted $\pi=ph/m$ and used $\mathbb E_p[h^2]=m^2+\operatorname{Var}_p(h)$. Simply replacing prior draws by posterior draws in $\hat m_K$ would generally overestimate $m$.

### What if we could sample from the posterior?

**Corollary 6.2 (A posterior gradient estimator).** Let $Z_1,\ldots,Z_K$ be independent draws from $\pi(z)=p_\theta(z\mid x)$ at the current $\theta$. If the conditional score has a finite second moment, then

$$
\hat g_K=\frac1K\sum_{k=1}^K s_\theta(Z_k)
$$

satisfies

$$
\mathbb E[\hat g_K]=\nabla_\theta\log p_\theta(x),\qquad
\operatorname{Cov}(\hat g_K)=\frac1K\operatorname{Cov}_\pi(s_\theta(Z)).
$$

*Proof.* By Theorem 6.1, each summand has the desired mean. For the covariance, let $V_k=s_\theta(Z_k)-\mathbb E_\pi[s_\theta(Z)]$. Then

$$
\operatorname{Cov}(\hat g_K)
=\frac1{K^2}\sum_{i,j}\mathbb E[V_i V_j^\top].
$$

When $i\ne j$, independence gives $\mathbb E[V_i V_j^\top]=\mathbb E[V_i]\mathbb E[V_j]^\top=0$. Each of the $K$ diagonal terms is $\operatorname{Cov}_\pi(s_\theta(Z))$. Dividing by $K^2$ gives the result. $\square$

Notice that $\pi$ depends on $\theta$. We have already taken the derivative in Theorem 6.1. At the current value of $\theta$, we only need to estimate the resulting expectation. We will use the same idea for the encoder gradient.

### How can we obtain these samples?

We can evaluate $p_\theta(x,z)$ at any given $z$. Normalizing it requires the marginal likelihood we are trying to compute,

$$
p_\theta(z\mid x)=\frac{p_\theta(x,z)}{\int p_\theta(x,u)\,\mathrm du}.
$$

Some Markov chain Monte Carlo methods can use the unnormalized density. Running a separate chain for each image while $\theta$ keeps changing can be expensive. We would like a fast way to propose plausible values of $z$ for each $x$.

We therefore introduce a distribution $q_\phi(z\mid x)$ that we can both sample from and evaluate. A single neural network, the **encoder**, will return its parameters for any input image. We still need to decide how to use these samples and how to learn $\phi$.

## 7. Importance Sampling

Suppose we want to compute $I=\int a(z)\,\mathrm dz$. If $q$ is a density that is positive wherever $a$ is nonzero, we can multiply and divide by $q(z)$,

$$
I=\int\frac{a(z)}{q(z)}q(z)\,\mathrm dz
=\mathbb E_q\left[\frac{a(Z)}{q(Z)}\right].
$$

We are free to visit some regions more often, provided we correct for how often we visit them. This is **importance sampling**.

For our problem, let $q(z)=q_\phi(z\mid x)$ and define the importance weight

$$
W(z)=\frac{p_\theta(x,z)}{q(z)}
=\frac{p(z)}{q(z)}p_\theta(x\mid z).
$$

**Theorem 7.1 (Importance sampling for the marginal likelihood).** Suppose $q>0$ wherever $\pi>0$. For $Z_1,\ldots,Z_K$ drawn independently from $q$, let $\hat m_{q,K}=K^{-1}\sum_k W(Z_k)$. Then

$$
\mathbb E_q[\hat m_{q,K}]=m,\qquad
\frac{\operatorname{Var}_q(\hat m_{q,K})}{m^2}
=\frac1K\chi^2(\pi\|q).
$$

The variance is zero if and only if $q=\pi$ almost everywhere. Both sides of the variance identity may be infinite.

*Proof.* Integrating $W$ against $q$ gives $\int p_\theta(x,z)\,\mathrm dz=m$. By linearity, the average also has mean $m$. From Bayes' rule,

$$
\frac{W(z)}{m}
=\frac{p_\theta(x,z)}{p_\theta(x)q(z)}
=\frac{\pi(z)}{q(z)}.
$$

First assume $W$ has a finite second moment. Since $\mathbb E_q[W/m]=1$, independence gives

$$
\frac{\operatorname{Var}_q(\hat m_{q,K})}{m^2}
=\frac1K\mathbb E_q\left[\left(\frac{W}{m}-1\right)^2\right]
=\frac1K\chi^2(\pi\|q).
$$

If $\mathbb E_q[W^2]=\infty$, then $\hat m_{q,K}^2\ge W(Z_1)^2/K^2$ has infinite mean as well. The squared term in the display has expectation zero exactly when $\pi/q=1$ almost surely under $q$. The support assumption then gives equality of the two distributions. $\square$

Setting $q=p$ recovers Theorem 5.2. Setting $q=\pi$ gives $W(z)=m$ for every posterior draw, up to null sets. But evaluating that weight requires the normalized posterior density. The ability to sample from the posterior alone does not supply this density.

## 8. The Evidence Lower Bound

For any admissible proposal $q_\phi$, we have the exact identity

$$
\log p_\theta(x)
=\log\mathbb E_{q_\phi(z\mid x)}
\left[\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
$$

Can we maximize the right side over both $\theta$ and $\phi$? Look at the left side. For fixed $\theta$, it is constant in $\phi$. Inside the integral, the two occurrences of $q_\phi$ cancel. This identity alone gives us no way to train the encoder.

Recall the log bias in Lemma 5.1. If we use a single importance sample, its expected log weight is a lower bound. How much do we lose by optimizing this bound?

**Theorem 8.1 (ELBO and its exact gap).** Suppose $q_\phi(z\mid x)$ and $p_\theta(z\mid x)$ are positive on the same support. Define the **evidence lower bound** (ELBO) by

$$
\mathcal L(\theta,\phi;x)=
\mathbb E_{q_\phi(z\mid x)}
\left[\log\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].
$$

Then

$$
\boxed{\log p_\theta(x)-\mathcal L(\theta,\phi;x)
=D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p_\theta(z\mid x)\big)\ge0}.
$$

Equality holds if and only if the encoder distribution equals the posterior almost everywhere.

*Proof.* Write $q=q_\phi(z\mid x)$ and $\pi=p_\theta(z\mid x)$. Since $p_\theta(x,z)=m\pi(z)$,

$$
\begin{aligned}
\mathcal L
&=\int q(z)\log\frac{m\pi(z)}{q(z)}\,\mathrm dz\\
&=\log m+\int q(z)\log\frac{\pi(z)}{q(z)}\,\mathrm dz\\
&=\log m-D_{\mathrm{KL}}(q\|\pi).
\end{aligned}
$$

For the sign, apply $\log t\le t-1$ from Lemma 5.1 to $t=\pi(z)/q(z)$. Integrating gives

$$
\mathbb E_q\left[\log\frac{\pi(Z)}{q(Z)}\right]
\le\int(\pi(z)-q(z))\,\mathrm dz=0.
$$

Equality requires $\pi/q=1$ almost surely under $q$, which proves the claim. $\square$

We now have a use for the log bias. With $\theta$ fixed, **making the bound tighter trains the encoder to approximate the posterior**. We can evaluate the integrand of $\mathcal L$ without ever computing $p_\theta(x)$.

### How does the same objective train both networks?

We have seen two expressions for the ELBO. A third follows by factoring the joint density into the prior and the conditional density.

**Lemma 8.2 (Reconstruction and prior KL).** If the prior is fixed and the encoder and decoder have separate parameters, then

$$
\mathcal L
=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]
-D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z)),
$$

and $\nabla_\theta\mathcal L=\mathbb E_{q_\phi(z\mid x)}[s_\theta(Z)]$.

*Proof.* Factor $p_\theta(x,z)=p_\theta(x\mid z)p(z)$ inside the logarithm,

$$
\begin{aligned}
\mathcal L
&=\mathbb E_q[\log p_\theta(x\mid Z)+\log p(Z)-\log q(Z)]\\
&=\mathbb E_q[\log p_\theta(x\mid Z)]
 -\int q(z)\log\frac{q(z)}{p(z)}\,\mathrm dz.
\end{aligned}
$$

The integral is $D_{\mathrm{KL}}(q\|p)$. Both $q$ and $p$ are fixed when differentiating with respect to $\theta$. The derivative of the KL term is zero, and moving $\nabla_\theta$ inside the first expectation gives the result. $\square$

**Fix the decoder.** From Theorem 8.1, maximizing the average ELBO over $\phi$ is equivalent to minimizing

$$
\frac1N\sum_{i=1}^N
D_{\mathrm{KL}}(q_\phi(z\mid x_i)\|p_\theta(z\mid x_i)).
$$

The same encoder predicts a distribution for every image. This is called **amortized inference**. It saves us from fitting a separate set of variational parameters for every $x_i$.

**Fix the encoder.** Compare Lemma 8.2 with Fisher's identity,

$$
\begin{aligned}
\nabla_\theta\log p_\theta(x)&=\mathbb E_{p_\theta(z\mid x)}[s_\theta(Z)],\\
\nabla_\theta\mathcal L&=\mathbb E_{q_\phi(z\mid x)}[s_\theta(Z)].
\end{aligned}
$$

The function being averaged is identical. Only the distribution used to average it changes. If the encoder recovers the exact posterior at the current $\theta$, the two gradients agree there. In general, maximizing the ELBO can give a different solution from MLE. As we change $\theta$, the posterior changes as well. Some posteriors are easier for our encoder family to approximate than others.

### Why should the latent variable depend on the image?

The simplest choice is $q_\phi(z\mid x)=p(z)$ for every image. The prior KL vanishes. We can now see what this choice costs us.

**Lemma 8.3 (Independent pairing).** Let $X\sim P_0$ have a finite second moment and let $Z\sim p(z)$ be independent of $X$. Write $\bar x=\mathbb E[X]$. For any decoder with a finite second moment,

$$
\mathbb E\|X-G_\theta(Z)\|^2
=\mathbb E\|X-\bar x\|^2
+\mathbb E\|\bar x-G_\theta(Z)\|^2.
$$

Thus a decoder that can output the constant $\bar x$ minimizes this expected squared error by doing so almost surely.

*Proof.* Write $X-G_\theta(Z)=(X-\bar x)+(\bar x-G_\theta(Z))$ and expand the squared norm. The cross term is

$$
\begin{aligned}
2\mathbb E[(X-\bar x)^\top(\bar x-G_\theta(Z))]
&=2\mathbb E[X-\bar x]^\top\mathbb E[\bar x-G_\theta(Z)]\\
&=0.
\end{aligned}
$$

The first equality follows from independence. The first squared term in the claim is fixed, and the second is nonnegative. Its minimum is zero exactly when $G_\theta(Z)=\bar x$ almost surely. $\square$

For our Gaussian decoder, maximizing $\log p_\theta(x\mid z)$ is equivalent to minimizing the squared error for that pair. When $K=1$, naive prior sampling pairs each photograph with an unrelated $z$. Over repeated draws, every $z$ faces the same distribution of target photographs. The best prediction under squared error is the average photograph.

This argument concerns $\mathbb E_{P_0}\mathbb E_{p(z)}[\log p_\theta(X\mid Z)]$. In maximum likelihood, the expectation over $Z$ is inside the logarithm. Lemma 8.3 does not imply that maximum likelihood favors the average photograph.

This explains why the encoder matters. Once $Z$ is drawn conditionally on $X$, different values of $z$ can be associated with different images. The independence step in the proof no longer applies in general.

**Which KL are we minimizing?** The gap to the log likelihood is $D_{\mathrm{KL}}(q\|\pi)$. The penalty in the reconstruction formula is $D_{\mathrm{KL}}(q\|p)$. We can compute the latter. Minimizing it alone would remove the dependence on $x$ that we just introduced.

The relative variance of the importance weights involves yet another quantity, $\chi^2(\pi\|q)$. Like the ELBO gap, it vanishes at $q=\pi$. With a restricted encoder family, minimizing one need not minimize the other.

## 9. Stochastic Gradient Estimation

For the decoder, we sample from $q_\phi(z\mid x)$ and differentiate with respect to $\theta$. For the encoder, changing $\phi$ also changes which values of $z$ we are likely to sample. How do we account for this change?

### Differentiate the density

Fix $x$ and suppress it in the notation. Consider

$$
J(\phi)=\mathbb E_{q_\phi(z)}[f_\phi(Z)]
=\int f_\phi(z)q_\phi(z)\,\mathrm dz.
$$

Changing $\phi$ can change both the value assigned to each $z$ and the probability assigned to its neighborhood. The product rule keeps track of both.

**Theorem 9.1 (Score function identity).** Under the regularity conditions in Section 6, let $u_\phi(z)=\nabla_\phi\log q_\phi(z)$. Then

$$
\nabla_\phi J(\phi)=\mathbb E_{q_\phi}
\big[\nabla_\phi f_\phi(Z)+f_\phi(Z)u_\phi(Z)\big],
$$

where both derivatives inside the expectation hold $z$ fixed.

*Proof.* Differentiate the product inside the integral,

$$
\begin{aligned}
\nabla_\phi J
&=\int\big[q_\phi(z)\nabla_\phi f_\phi(z)
  +f_\phi(z)\nabla_\phi q_\phi(z)\big]\,\mathrm dz\\
&=\int q_\phi(z)\big[\nabla_\phi f_\phi(z)
  +f_\phi(z)\nabla_\phi\log q_\phi(z)\big]\,\mathrm dz.
\end{aligned}
$$

The second line follows by multiplying and dividing the second term by $q_\phi(z)$. This is the desired expectation. $\square$

If $f$ has no explicit dependence on $\phi$, the first term vanishes. We obtain

$$
\boxed{\nabla_\phi\mathbb E_{q_\phi}[f(Z)]
=\mathbb E_{q_\phi}[f(Z)\nabla_\phi\log q_\phi(Z)]}.
$$

**Does the sampling distribution on the right still depend on $\phi$?** Yes. Its change has already contributed the term $f(z)\nabla_\phi\log q_\phi(z)$. For example, at $\phi=\phi_0$ the gradient estimate is

$$
\hat g(\phi_0)=\frac1K\sum_{k=1}^K
 f(Z_k)\left.\nabla_\phi\log q_\phi(Z_k)\right|_{\phi=\phi_0},
 \qquad Z_k\overset{\mathrm{i.i.d.}}{\sim}q_{\phi_0}.
$$

We evaluate this average at the current parameter value. Differentiating the entire right side again would ask for a second derivative.

### Apply the identity to the ELBO

Here $f_\phi$ also contains $\phi$ explicitly. With $\theta$ and $x$ fixed, let

$$
f_\phi(z)=\log p_\theta(x,z)-\log q_\phi(z\mid x).
$$

At a fixed $z$, we have $\nabla_\phi f_\phi(z)=-u_\phi(z)$. It is tempting to differentiate this term alone. What gradient would we get on average?

**Lemma 9.2 (Mean of the score).** Under the conditions of Theorem 9.1,

$$
\mathbb E_{q_\phi}[u_\phi(Z)]=0.
$$

*Proof.* Using the definition of the score and normalization of the density,

$$
\begin{aligned}
\mathbb E_{q_\phi}[u_\phi(Z)]
&=\int q_\phi(z)\frac{\nabla_\phi q_\phi(z)}{q_\phi(z)}\,\mathrm dz\\
&=\nabla_\phi\int q_\phi(z)\,\mathrm dz
=\nabla_\phi 1=0.
\end{aligned}
$$

The second line uses the fixed support and differentiation under the integral. $\square$

Thus differentiating only the explicit dependence would give zero in expectation. Applying the full product rule in Theorem 9.1 gives

$$
\begin{aligned}
\nabla_\phi\mathcal L
&=\mathbb E_q[-u_\phi(Z)+f_\phi(Z)u_\phi(Z)]\\
&=\mathbb E_q[f_\phi(Z)u_\phi(Z)]\\
&=\mathbb E_q[(f_\phi(Z)-b)u_\phi(Z)].
\end{aligned}
$$

The last equality holds for any baseline $b=b(x)$ that is constant with respect to $Z$, since $b\,\mathbb E_q[u_\phi(Z)]=0$. Such a baseline can help reduce variance.

When nonzero, the score points in the direction of steepest increase of the log density at the sampled $z$. In gradient ascent, a draw with $f_\phi(z)>b$ contributes an update in that direction. This gives us a way to train the encoder even when $f_\phi$ cannot be differentiated with respect to $z$.

Our decoder is a differentiable network. In particular, it can tell us how the reconstruction would change if we moved $z$ slightly. The score estimator above uses only the value of $f_\phi$ at the sampled point. Can we also use this local derivative?

### Differentiate the sampled value

Recall Section 2. To draw a sample, we can transform a simple source of randomness. We now apply the same idea to the encoder. Suppose

$$
\epsilon\sim r(\epsilon),\qquad Z=T_\phi(x,\epsilon)\sim q_\phi(z\mid x),
$$

where $r$ is fixed. If we hold $\epsilon$ fixed and change $\phi$, the sampled value $T_\phi(x,\epsilon)$ can move. This is the **reparameterization trick**.

**Theorem 9.3 (Pathwise gradient).** Suppose $T_\phi$ and $f_\phi$ are differentiable almost everywhere and we can differentiate the composed function under the expectation over $r$. Write $J_\phi T_\phi$ for the Jacobian of $T_\phi$ with respect to $\phi$. Then, for column gradients,

$$
\nabla_\phi J(\phi)=\mathbb E_r\!\left[
\left.\partial_\phi f_\phi(z)\right|_{z=T_\phi}
+(J_\phi T_\phi)^\top\nabla_z f_\phi(T_\phi)
\right].
$$

Here $T_\phi$ abbreviates $T_\phi(x,\epsilon)$ and $\partial_\phi$ holds $z$ fixed.

*Proof.* Since $T_\phi(x,\epsilon)$ has distribution $q_\phi(z\mid x)$,

$$
J(\phi)=\int f_\phi(T_\phi(x,\epsilon))r(\epsilon)\,\mathrm d\epsilon.
$$

The density $r$ is independent of $\phi$. Move the derivative inside this integral. For each component $\phi_j$, the chain rule gives

$$
\frac{\mathrm d}{\mathrm d\phi_j}f_\phi(T_\phi)
=\left.\frac{\partial f_\phi(z)}{\partial\phi_j}\right|_{z=T_\phi}
+\sum_{a=1}^d
\frac{\partial f_\phi}{\partial z_a}(T_\phi)
\frac{\partial T_{\phi,a}}{\partial\phi_j}.
$$

Stacking the components and averaging over $r$ proves the formula. $\square$

The two gradient identities describe the same change in an expectation. In Theorem 9.1, we hold a location $z$ fixed and track how its density changes. In Theorem 9.3, we hold the random input $\epsilon$ fixed and track how its output moves. Both include any explicit dependence of $f_\phi$ on $\phi$.

Theorem 2.1 only guaranteed a measurable transformation. Here we also need **a transformation through which we can differentiate**. For a Gaussian encoder, the second construction is particularly simple. We can then use ordinary backpropagation through the decoder and the sampled $z$.

## 10. The Gaussian VAE

Let the encoder return two vectors, $\mu=\mu_\phi(x)$ and $v=v_\phi(x)$, where $v_j=\log\sigma_j^2$. Each component of $v$ can take any real value. We choose

$$
q_\phi(z\mid x)=\mathcal N\!\left(\mu,\operatorname{diag}(e^v)\right).
$$

The exponential acts on each coordinate, and $\odot$ denotes elementwise multiplication.

**Lemma 10.1 (Gaussian reparameterization).** For $\epsilon\sim\mathcal N(0,I_d)$,

$$
Z=\mu+e^{v/2}\odot\epsilon
\quad\Longrightarrow\quad Z\sim q_\phi(z\mid x).
$$

*Proof.* For each coordinate $j$ and any real $t$,

$$
\Pr(Z_j\le t\mid x)
=\Pr\!\left(\epsilon_j\le\frac{t-\mu_j}{e^{v_j/2}}\right)
=\Phi\!\left(\frac{t-\mu_j}{e^{v_j/2}}\right).
$$

This is the distribution function of $\mathcal N(\mu_j,e^{v_j})$. Conditional on $x$, each $Z_j$ is a function of its own independent $\epsilon_j$, so the coordinates are independent. Their joint law is the stated diagonal Gaussian. $\square$

**Lemma 10.2 (KL to the standard normal).** For this encoder and $p(z)=\mathcal N(0,I_d)$,

$$
D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z))
=\frac12\sum_{j=1}^d(\mu_j^2+e^{v_j}-1-v_j).
$$

*Proof.* Both densities factor over coordinates. Taking the logarithm of their ratio cancels the common factors of $2\pi$ and gives

$$
\log\frac{q_\phi(z\mid x)}{p(z)}
=\frac12\sum_{j=1}^d
\left[z_j^2-v_j-\frac{(z_j-\mu_j)^2}{e^{v_j}}\right].
$$

Under $q_\phi$, we have $\mathbb E[Z_j^2]=\operatorname{Var}(Z_j)+\mu_j^2=e^{v_j}+\mu_j^2$. Also $\mathbb E[(Z_j-\mu_j)^2]/e^{v_j}=1$. Substituting both expectations gives the formula. $\square$

This also explains what happens if we let an encoder variance approach zero. Then $v_j\to-\infty$ and the contribution $-v_j/2$ diverges. The KL term makes an arbitrarily precise continuous code expensive.

### The loss for one image

We can now write the training loss explicitly. Define the reconstruction cost for a given $z$ by

$$
R_\theta(x,z)=\frac{\|x-G_\theta(z)\|^2}{2\sigma_x^2}.
$$

**Theorem 10.3 (Negative ELBO for the Gaussian VAE).** Under the models in Sections 4 and 10, with $z_\epsilon=\mu+e^{v/2}\odot\epsilon$,

$$
\begin{aligned}
-\mathcal L(\theta,\phi;x)
&=\mathbb E_\epsilon[R_\theta(x,z_\epsilon)]\\
&\quad+\frac12\sum_{j=1}^d(\mu_j^2+e^{v_j}-1-v_j)
+\frac D2\log(2\pi\sigma_x^2).
\end{aligned}
$$

Replacing the expectation by one fresh draw gives **an unbiased estimate of the negative ELBO** and, under the conditions of Theorem 9.3, an unbiased stochastic gradient of that objective.

*Proof.* Taking the negative logarithm of the conditional Gaussian density yields

$$
-\log p_\theta(x\mid z)
=\frac D2\log(2\pi\sigma_x^2)+R_\theta(x,z).
$$

By Lemma 8.2, $-\mathcal L$ is the expectation of this quantity under $q_\phi$ plus the prior KL. Lemma 10.1 converts that expectation to one over $\epsilon$, and Lemma 10.2 evaluates the KL exactly. This gives the displayed expression.

Only $R_\theta(x,z_\epsilon)$ is random once $x$ and the parameters are fixed. Its expectation is the first term. Since the law of $\epsilon$ is fixed, Theorem 9.3 and differentiation under the integral for $\theta$ give $\mathbb E_\epsilon[\nabla_{\theta,\phi} R_\theta]=\nabla_{\theta,\phi}\mathbb E_\epsilon[R_\theta]$, including the path through $z_\epsilon$. Adding the deterministic terms proves the gradient claim. $\square$

**What reaches the encoder?** Let $a_j=\partial R_\theta(x,z)/\partial z_j$ at $z=z_\epsilon$. For the one-draw loss $\hat J$, the chain rule gives

$$
\frac{\partial\hat J}{\partial\mu_j}=a_j+\mu_j,\qquad
\frac{\partial\hat J}{\partial v_j}
=\frac12 a_j e^{v_j/2}\epsilon_j+\frac12(e^{v_j}-1).
$$

Indeed, $\partial z_j/\partial\mu_j=1$ and $\partial z_j/\partial v_j=e^{v_j/2}\epsilon_j/2$. Both encoder outputs receive a reconstruction gradient. Treating $z$ as a constant would drop both terms containing $a_j$.

## 11. Training and Sampling

For a minibatch of $B$ images, we average the losses over images. **We sum the squared errors over pixels and the KL terms over latent coordinates.** The following PyTorch code uses one latent draw per image. The encoder returns two tensors of shape $(B,d)$, and the decoder returns a tensor with the same shape as the input images.

```python
import torch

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

At generation time, we know the prior. For a decoder in evaluation mode, the sampling procedure in Section 4 is simply

```python
@torch.no_grad()
def generate(decoder, n, d, sigma_x):
    ref = next(decoder.parameters())
    z = torch.randn(n, d, device=ref.device, dtype=ref.dtype)
    mean_x = decoder(z)
    return mean_x + sigma_x * torch.randn_like(mean_x)
```

Displaying `mean_x` is common. It shows a conditional mean. The last line also draws the observation noise, as required for an exact sample from our Gaussian model. Neither operation needs an input photograph or the encoder.

## 12. What Did We Estimate?

Return to one observed photograph $x$. At the beginning, we wanted to evaluate $\log p_\theta(x)$. By the end, one draw from the encoder was enough for a stochastic update. What changed?

Let $Z_1,\ldots,Z_K$ be independent draws from $q_\phi(z\mid x)$ and $W_k=p_\theta(x,Z_k)/q_\phi(Z_k\mid x)$. Consider three quantities,

$$
A_K=\frac1K\sum_k W_k,\qquad
B_K=\log\left(\frac1K\sum_k W_k\right),\qquad
C_K=\frac1K\sum_k\log W_k.
$$

**Lemma 12.1 (Where we put the logarithm).** Assuming the expectations are finite,

$$
\mathbb E[A_K]=p_\theta(x),\qquad
\mathcal L=\mathbb E[C_K]\le\mathbb E[B_K]\le\log p_\theta(x).
$$

*Proof.* The first equality is Theorem 7.1. Each $\log W_k$ has expectation $\mathcal L$ by definition, so the same holds for their average. For each realization, apply $\log t\le t-1$ to $W_k/A_K$ and average,

$$
C_K-B_K
=\frac1K\sum_k\log\frac{W_k}{A_K}
\le\frac1K\sum_k\left(\frac{W_k}{A_K}-1\right)=0.
$$

Taking expectations gives the first inequality. Applying the same log inequality to $A_K/p_\theta(x)$ and using $\mathbb E[A_K]=p_\theta(x)$ gives the second. $\square$

At $K=1$, $B_1=C_1$. An individual log weight can exceed $\log p_\theta(x)$. The lower bound is a statement about its expectation. For larger $K$, averaging log weights still estimates the same ELBO. Taking the log after averaging weights gives a different objective in expectation.

The code in Section 11 takes one more step. It evaluates the prior KL analytically and samples only the reconstruction term. It gives an unbiased gradient of the negative ELBO. The gap between the ELBO and the log likelihood is exactly the posterior KL in Theorem 8.1.

We introduced $Z$ to make sampling easy. We introduced $q_\phi(z\mid x)$ once we had to explain an observed image. Finally, we introduced $\epsilon$ to differentiate through a draw from $q_\phi$. At generation time we draw $Z$ from the prior and $\eta$ for the observation noise. The encoder noise $\epsilon$ is no longer needed.

### Three ways to read the ELBO

For a fixed image $x$, the following three expressions are equal. Each answers a different question.

**How did we obtain the objective?** Change the distribution used for Monte Carlo integration and take the expected log weight,

$$
\mathcal L(\theta,\phi;x)
=\mathbb E_{q_\phi(z\mid x)}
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
=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid Z)]
-D_{\mathrm{KL}}\big(q_\phi(z\mid x)\|p(z)\big).
$$

The second expression contains the two quantities we found difficult to evaluate, $p_\theta(x)$ and $p_\theta(z\mid x)$. In the third expression, both have disappeared. This is why we can train the model.

The name **variational autoencoder** now makes sense. During training, the encoder maps an image to a distribution over latent codes and the decoder reconstructs the image from a sampled code. This gives the autoencoder structure. **We learn the encoder by optimizing over a family of approximate posteriors.** This is the variational part.

### Further reading

- Olav Kallenberg (2021). [Foundations of Modern Probability](https://doi.org/10.1007/978-3-030-61871-1), 3rd ed., Lemma 4.22. Theorem 2.1 is the special case with a single target distribution.
- Olivier Cappé, Eric Moulines and Tobias Rydén (2005). [Inference in Hidden Markov Models](https://people.bordeaux.inria.fr/pierre.delmoral/hmm-cappe-moulines-ryden.pdf), Chapter 5. See the discussion of Fisher's identity for latent variable models.
- Diederik P. Kingma and Max Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), Sections 2.2–2.4 and Appendix B. These sections derive the stochastic variational objective, the reparameterization trick and the Gaussian KL.
- Yuri Burda, Roger Grosse and Ruslan Salakhutdinov (2016). [Importance Weighted Autoencoders](https://arxiv.org/abs/1509.00519), Section 3. The expected value of $B_K$ in Lemma 12.1 is the importance-weighted bound.
