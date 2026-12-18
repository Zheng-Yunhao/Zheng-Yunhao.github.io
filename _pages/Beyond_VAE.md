# Beyond the VAE

## 1. Fixing a Broken ELBO

Suppose our dataset contains just two portraits of the same person. In one she smiles. In the other she looks serious. Each portrait occurs half the time.

We train two models. The first assigns a different code to each portrait and reconstructs both perfectly. The second ignores its input, flips a fair coin and displays one of the two portraits. **Both models attain the best possible ELBO.** How can we tell them apart?

This note builds on [Variational Autoencoder](/teaching/vae/). We will keep returning to the same three questions. What does the code remember about this particular face? How do we infer its value? Where does a new code come from at generation time?

### The cost of sending one image

In the [first lecture](/teaching/vae/#section-9) we maximized the evidence lower bound for an observation $x$. Here we average its negative over the data distribution $P_0$. Let $X\sim P_0$ and then $Z\sim q_\phi(z\mid X)$. We measure costs in nats, using natural logarithms.

$$
\begin{aligned}
-\mathbb E_X\mathcal L(\theta,\phi;X)
&=\underbrace{\mathbb E_{X,Z}[-\log p_\theta(X\mid Z)]}_{\text{distortion }D}\\
&\quad+\underbrace{\mathbb E_X D_{\mathrm{KL}}\!\left(q_\phi(z\mid X)\|p(z)\right)}_{\text{rate }R}.
\end{aligned}
$$

The distortion measures the surprise left in the image once the decoder has seen its code. The rate compares each image's encoder distribution with the prior. Here $D$ denotes distortion. We will write out the image dimension when we need it.

Suppose we encode many images and erase the image labels. The remaining codes follow the **aggregated posterior**

$$
q_\phi(z)=\mathbb E_{X\sim P_0}\!\left[q_\phi(z\mid X)\right].
$$

The difference between knowing the image and forgetting it is measured by mutual information,

$$
I(X;Z)=\mathbb E_{X,Z}\!\left[\log\frac{q_\phi(Z\mid X)}{q_\phi(Z)}\right].
$$

**Theorem 1.1 (Two bounds on the information in a code).** Assume the relevant entropies and expectations are finite. Under the data and encoder joint distribution,

$$
H(X)-D\ \le\ I(X;Z)\ \le\ R.
$$

The two gaps have different causes. Write $q_\phi(x\mid z)$ for the conditional distribution of the data given an encoded value under this joint distribution. Then

$$
\begin{aligned}
R-I(X;Z)&=D_{\mathrm{KL}}(q_\phi(z)\|p(z)),\\
D-H(X\mid Z)&=\mathbb E_Z D_{\mathrm{KL}}(
q_\phi(x\mid Z)\|p_\theta(x\mid Z)).
\end{aligned}
$$

*Proof.* Insert the aggregate density into the log ratio defining the rate,

$$
\begin{aligned}
R&=\mathbb E_{X,Z}\log\frac{q_\phi(Z\mid X)}{q_\phi(Z)}
+\mathbb E_Z\log\frac{q_\phi(Z)}{p(Z)}\\
&=I(X;Z)+D_{\mathrm{KL}}(q_\phi(z)\|p(z)).
\end{aligned}
$$

For the distortion, add and subtract the conditional log density of the data,

$$
\begin{aligned}
D&=\mathbb E_{X,Z}[-\log q_\phi(X\mid Z)]\\
&\quad+\mathbb E_{X,Z}\log\frac{q_\phi(X\mid Z)}{p_\theta(X\mid Z)}.
\end{aligned}
$$

The first expectation is $H(X\mid Z)$. Conditioning the second on $Z$ gives the stated conditional KL. Use $I(X;Z)=H(X)-H(X\mid Z)$ and nonnegativity of both KL terms. The same argument works with differential entropies when they exist and are finite. $\square$

A rate of zero forces the code to carry no information. A large rate admits two explanations. The code may identify an image, or the whole cloud of codes may simply be far from the prior. For example, an encoder that always returns $\mathcal N(5,1)$ against a standard normal prior spends $12.5$ nats on every image and remembers nothing.

### An entire line of equally good models

Label the two portraits $0$ and $1$. Give $Z$ a fair binary prior. The encoder copies the label with probability $1-\varepsilon$ and flips it with probability $\varepsilon$. The decoder uses the same rule in reverse. Since the labels are equally likely, the aggregate is uniform and the decoder is the true conditional for this encoder. Both gaps in Theorem 1.1 vanish.

$$
\begin{aligned}
D&=-\varepsilon\log\varepsilon-(1-\varepsilon)\log(1-\varepsilon),\\
R&=\log 2-D,\qquad \mathbb E_X\mathcal L=-\log 2.
\end{aligned}
$$

Take $0\log 0=0$. At $\varepsilon=0$, the decoder knows which portrait to return. At $\varepsilon=1/2$, seeing $Z$ is useless. Every intermediate model fits the observed distribution exactly.

<!-- figure: same-elbo | Two portraits, one ELBO | Each line carries probability from a portrait to a code. At a flip probability of 0.5, either portrait leads to either code equally often. Watch the total length of the two cost bars. -->

This is the issue behind [Fixing a Broken ELBO · Alemi et al., 2018](https://proceedings.mlr.press/v80/alemi18a.html). The bound is valid. Its value alone cannot select a representation along this line.

One remedy in the paper is to minimize distortion at a target rate. In their toy experiment the authors use a soft penalty of the form $D+|R-R^*|$. On our portrait line, the cost falls until the rate reaches the target $R^*$ and stays flat above it. If we need a specific point, we can impose $R=R^*$ directly. For instance, $R^*=\tfrac12\log 2$ leaves exactly half of the portrait uncertainty for the decoder. A target rate is most informative when we also monitor aggregate mismatch.

## 2. β-VAE and the Price of a Nat

Suppose our goal is to reconstruct faces as well as possible within an average rate budget $C$. The constrained problem is

$$
\min_{\theta,\phi} D\quad\text{subject to}\quad R\le C.
$$

For a fixed multiplier $\beta\ge0$, the Lagrangian is $D+\beta(R-C)$. Dropping the constant gives the objective of [β-VAE · Higgins et al., 2017](https://openreview.net/forum?id=Sy2fzU9gl),

$$
\boxed{\ \min_{\theta,\phi}\ D+\beta R\ }.
$$

In the original VAE, saving one nat of distortion exactly offsets spending one more nat of rate. When $\beta=3$, an additional nat is worthwhile only if it saves at least three nats of distortion. A fixed multiplier does not guarantee a specified budget in a nonconvex network.

Apply this to the portraits. Along our line the cost is $\log 2+(\beta-1)R$. If $\beta>1$, the cheapest model forgets everything. If $0\le\beta<1$, the cheapest model transmits the entire label. In the latter case, the negative weighted cost can even exceed the log evidence.

**Lemma 2.1 (What increasing β guarantees).** Fix the family of models. If $\beta_2>\beta_1\ge0$ and $(D_1,R_1)$ and $(D_2,R_2)$ are global optima at the two prices, then $R_2\le R_1$ and $D_2\ge D_1$.

*Proof.* Optimality at the two prices gives

$$
\begin{aligned}
D_1+\beta_1R_1&\le D_2+\beta_1R_2,\\
D_2+\beta_2R_2&\le D_1+\beta_2R_1.
\end{aligned}
$$

Adding gives $(\beta_2-\beta_1)(R_2-R_1)\le0$. The first inequality now gives $D_1-D_2\le\beta_1(R_2-R_1)\le0$. $\square$

### A curved trade-off we can solve

Let $X$ be a standardized scalar feature of a face, with $X\sim\mathcal N(0,1)$. For $0\le\rho<1$, take an independent standard normal $\epsilon$ and set

$$
Z=\rho X+\sqrt{1-\rho^2}\,\epsilon,\qquad p(z)=\mathcal N(0,1).
$$

The best squared-error prediction of $X$ from $Z$ is $\rho Z$. Fix the decoder standard deviation at $1/2$. Can we calculate the optimal rate without training a network?

**Lemma 2.2 (A Gaussian operating point).** Within this family, after dropping the constant $\tfrac12\log(2\pi/4)$ from the distortion, the cost and its minimizer for $\beta>0$ are

$$
2e^{-2R}+\beta R,\quad R^*=\max\!\left\{0,\frac12\log\frac4\beta\right\}.
$$

*Proof.* The aggregate is standard normal. The Gaussian KL formula gives

$$
\begin{aligned}
R&=\tfrac12\mathbb E[\rho^2(X^2-1)-\log(1-\rho^2)]\\
&=-\tfrac12\log(1-\rho^2).
\end{aligned}
$$

The residual $X-\rho Z$ is jointly Gaussian with $Z$ and uncorrelated with it. It therefore has conditional mean zero. Its variance is $1-\rho^2=e^{-2R}$. Dividing by twice the decoder variance gives $2e^{-2R}$. The derivative of the total cost is $\beta-4e^{-2R}$ and the second derivative is positive. Enforce $R\ge0$ to obtain the result. $\square$

<!-- figure: rate-price | Where should the encoder stop spending? | The curve shows distortion up to a constant. Lines of equal cost have slope −β. At an interior optimum the line touches the curve. At β = 4 the best rate reaches zero. -->

This calculation also explains why a reported $\beta$ is hard to transfer across implementations. Averaging the pixel loss over all $HWC$ entries while summing the KL over latent coordinates multiplies the effective price by $HWC$.

```python
def beta_vae_loss(x, mean_x, mu, logvar, sigma_x, beta):
    # One reconstruction draw per image. sigma_x is fixed.
    error = (x - mean_x).flatten(1).square().sum(1)
    distortion = error / (2 * sigma_x**2)
    rate = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
    rate = rate.flatten(1).sum(1)
    return (distortion + beta * rate).mean()
```

### Will one coordinate learn to smile?

For a factorized prior, split the aggregate mismatch in Theorem 1.1 by inserting the product of the aggregate marginals,

$$
\begin{aligned}
R&=I(X;Z)+D_{\mathrm{KL}}\!\left(q_\phi(z)\,\middle\|\,\prod_j q_\phi(z_j)\right)\\
&\quad+\sum_j D_{\mathrm{KL}}(q_\phi(z_j)\|p(z_j)).
\end{aligned}
$$

The middle term is **total correlation**. Raising $\beta$ penalizes dependence among coordinates, information about the input and marginal mismatch together. Even independent coordinates may have ambiguous meanings. Rotate two independent standard normal factors by $45^\circ$. The new coordinates remain independent, yet each mixes both original factors.

[Chen et al., 2018](https://arxiv.org/abs/1802.04942) separate the terms to weight total correlation directly. [Burgess et al., 2018](https://arxiv.org/abs/1804.03599) instead explore a growing capacity target with a penalty of the form $\gamma|R-C(t)|$. Below the target this penalty rewards increasing the rate. As the shifted Gaussian in Section 1 showed, we must still check what those nats buy. [Locatello et al., 2019](https://proceedings.mlr.press/v97/locatello19a.html) explain the role of inductive assumptions in recovering meaningful factors.

## 3. IWAE and the Order of Averaging

Consider a different problem. We care about likelihood, and our decoder is fixed. The encoder often proposes a poor explanation for a particular portrait. Occasionally it finds an excellent one. What can we do with $K$ independent proposals?

Draw $Z_1,\ldots,Z_K$ from $q_\phi(z\mid x)$. The [importance weights](/teaching/vae/#importance-weights) correct for the proposal. Throughout this section assume the weights are positive, the proposal covers the posterior and the log expectations are finite.

$$
w_k=\frac{p_\theta(x,Z_k)}{q_\phi(Z_k\mid x)},\qquad
\mathbb E[w_k]=p_\theta(x).
$$

If we average the logs, we obtain a less noisy estimator of the same ELBO. [Burda, Grosse & Salakhutdinov, 2015](https://arxiv.org/abs/1511.06349) put the average **inside the logarithm**. The importance weighted autoencoder (IWAE) maximizes

$$
\mathcal L_K(x)=\mathbb E\!\left[\log\!\left(\frac1K\sum_{k=1}^K w_k\right)\right].
$$

For $K=1$ this is the ordinary ELBO. For a pair of weights $0.2$ and $1.8$, the mean log is approximately $-0.511$, while the log of the mean is zero. This is the same geometry as [the log-bias example](/teaching/vae/#log-bias).

**Theorem 3.1 (Monotonicity in the number of proposals).** For every $K\ge1$,

$$
\mathcal L_1(x)\le\mathcal L_K(x)\le\mathcal L_{K+1}(x)\le\log p_\theta(x).
$$

*Proof.* Use $K+1$ independent proposals. Each weight occurs exactly $K$ times among the $K+1$ averages formed by leaving out one proposal. Thus

$$
\frac1{K+1}\sum_i w_i
=\frac1{K+1}\sum_{j=1}^{K+1}
\left(\frac1K\sum_{i\ne j}w_i\right).
$$

Apply concavity of the log to the outer average. Its log is at least the average of the $K+1$ logs of the inner averages. Each of those logs has expectation $\mathcal L_K(x)$. Taking expectations gives the middle inequality. Iterate from $K=1$ for the first. Finally Jensen's inequality and unbiasedness of the weight average give the upper bound. $\square$

### A rare good proposal

Choose units so that $p_\theta(x)=1$. Suppose $w_k=0.2$ with probability $0.9$ and $w_k=8.2$ with probability $0.1$. The expected weight is one. If exactly $j$ of the $K$ draws hit the rare outcome, the weight average is $0.2+8j/K$. We can compute the expectation exactly,

$$
\mathcal L_K=\sum_{j=0}^K \binom Kj
0.1^j\,0.9^{K-j}\log\!\left(0.2+\frac{8j}{K}\right).
$$

<!-- figure: importance-bound | A bound in expectation | The blue curve averages over all possible batches. The moving dot is one random batch. Resample at the same K. A single estimate can exceed the log evidence even though the expected bound never does. -->

The law of large numbers gives almost sure convergence of the sample average to $p_\theta(x)$. To pass the limit through the expected log we need additional control. For example, if weights lie between two fixed positive constants, bounded convergence applies.

### Which sample gets the gradient?

For reparameterized proposals, hold the base noise fixed. Direct differentiation of the log of the sum gives

$$
\nabla_{\theta,\phi}\log\!\left(\frac1K\sum_k w_k\right)
=\sum_k\frac{w_k}{\sum_j w_j}\,\nabla_{\theta,\phi}\log w_k.
$$

The derivative includes the path through $Z_k$. A single large weight can dominate this update.

```algorithm
1. One importance-weighted update
Input: Batch of images $x_i$, encoder $q_\phi$, joint model $p_\theta$, number of draws $K$.
Output: Updated parameters $\theta,\phi$.
**for** each image $x_i$ **do**
  Draw $K$ independent base noises and reparameterize them to obtain $z_{i,1},\ldots,z_{i,K}$.
  For each $k$, compute $\log w_{i,k}\gets\log p_\theta(x_i,z_{i,k})-\log q_\phi(z_{i,k}\mid x_i)$.
  $\text{bound}_i\gets\operatorname{logsumexp}_k(\log w_{i,k})-\log K$.
**end for**
Ascend the batch mean of $\text{bound}_i$ through both networks.
```

```python
def iwae_loss(log_px_z, log_pz, log_qz_x):
    # Each tensor has shape [K, batch], with event axes summed.
    log_w = log_px_z + log_pz - log_qz_x
    log_k = log_w.new_tensor(log_w.shape[0]).log()
    return -(torch.logsumexp(log_w, dim=0) - log_k).mean()
```

Keep the sample axis separate from the batch axis. Averaging weights across images would combine estimates of different marginal densities. Also, tightness is a statement about objective values at fixed parameters. [Rainforth et al., 2018](https://arxiv.org/abs/1802.04537) show that the usual inference-network gradient can lose signal relative to its noise as $K$ grows.

## 4. Normalizing Flows and IAF

If most proposals miss the posterior, can we change where the samples land? Suppose a shadow on a face could be explained by head angle or by lighting. The posterior may concentrate along a curved band of compatible pairs. A diagonal Gaussian wastes samples away from that band.

[Rezende & Mohamed, 2015](https://proceedings.mlr.press/v37/rezende15.html) start from a tractable $Z_0\sim q_{\phi,0}(z_0\mid x)$ and apply a sequence of invertible transformations. For fixed $x$ let

$$
Z_t=f_t(Z_{t-1};x),\qquad t=1,\ldots,T.
$$

Sampling is straightforward. The challenge is to evaluate the density at the new point so that we can still compute an ELBO or an importance weight.

**Theorem 4.1 (Transporting the log density).** Suppose each map is differentiable and invertible with a differentiable inverse. At a transformed sample,

$$
\begin{aligned}
&\log q_{\phi,T}(z_T\mid x)=\log q_{\phi,0}(z_0\mid x)\\
&\qquad-\sum_{t=1}^T\log\left|\det
\frac{\partial f_t(z_{t-1};x)}{\partial z_{t-1}}\right|.
\end{aligned}
$$

*Proof.* The change of variables formula equates the probability of a small input region with the probability of its image. The local volume multiplier is the absolute Jacobian determinant, so

$$
q_{\phi,t}(z_t\mid x)\left|\det\frac{\partial z_t}{\partial z_{t-1}}\right|
=q_{\phi,t-1}(z_{t-1}\mid x).
$$

Take logarithms and sum over the steps. All intermediate log densities cancel. $\square$

If a map doubles local volume, density halves. Substituting the theorem into the ELBO places the log absolute determinants in the objective with a **plus sign**,

$$
\mathbb E_{Z_0}\!\left[
\log\frac{p_\theta(x,Z_T)}{q_{\phi,0}(Z_0\mid x)}
+\sum_t\log\left|\det\frac{\partial Z_t}{\partial Z_{t-1}}\right|
\right].
$$

### A rank-one update

A planar flow takes $f(z)=z+u\tanh(w^\top z+b)$. Every displacement is parallel to $u$. The projection onto $w$ decides how far to move. A dense determinant would be expensive, but the Jacobian differs from the identity by rank at most one.

**Lemma 4.2 (Planar determinant).** For this map,

$$
\det\frac{\partial f}{\partial z}
=1+(w^\top u)\big[1-\tanh^2(w^\top z+b)\big].
$$

The condition $w^\top u>-1$ suffices for invertibility.

*Proof.* Differentiate to obtain $I+u w^\top[1-\tanh^2(w^\top z+b)]$. The matrix determinant lemma $\det(I+ab^\top)=1+b^\top a$ gives the formula. If $y=f(z)$, the scalar $s=w^\top z+b$ solves

$$
w^\top y+b=s+(w^\top u)\tanh s.
$$

Under the stated condition the right side has positive derivative and ranges over the real line. The unique solution gives $z=y-u\tanh s$. $\square$

### A triangular update

[Kingma et al., 2016](https://arxiv.org/abs/1606.04934) use an inverse autoregressive flow (IAF). In an affine version of one step,

$$
z'_j=\mu_j(z_{<j},x)+\sigma_j(z_{<j},x)z_j,\qquad \sigma_j>0.
$$

The first $j-1$ inputs determine the shift and scale. The Jacobian is triangular and its log determinant is $\sum_j\log\sigma_j$. A masked network computes every shift and scale in parallel because all input coordinates are already available. Inverting the map for an arbitrary output generally requires recovering the input coordinates in order. Variational inference repeatedly samples in the fast direction and tracks the density along that same path.

For two coordinates try $z'_1=z_1$ and $z'_2=a(z_1^2-1)+s z_2$. The determinant is $s$. Bend the cloud with $a$ while keeping $s=1$. The coordinates become dependent even though every small area is preserved.

<!-- figure: flow-grid | Bending a Gaussian without losing its density | The grid and points undergo the same triangular map. Change the bend, then halve the vertical scale. The second operation doubles the density at every transported point. -->

```python
def flow_step(z, log_q, shift, log_scale):
    # The masked network sees x and strictly earlier coordinates.
    moved = shift + log_scale.exp() * z
    return moved, log_q - log_scale.sum(dim=-1)
```

In practice, alternate the ordering of coordinates between steps. To combine this with Algorithm 1, evaluate the joint density at the final sample and use its corrected log density in the denominator. The generative model can stay exactly as it was.

## 5. CVAE and Missing Information

Cover the lower half of a face. Call the visible part $c$ and the missing part $x$. Two different mouths can complete the same upper face. A squared-error predictor trained to return a single answer may average a smile and a neutral expression.

Here we want a distribution of completions. The conditional VAE (CVAE) of [Sohn, Lee & Yan, 2015](https://proceedings.neurips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) uses a conditional generative model together with an encoder that can see the answer during training,

$$
\begin{aligned}
p_\theta(x,z\mid c)&=p_\theta(z\mid c)\,p_\theta(x\mid z,c),\\
q_\phi(z\mid x,c)&\approx p_\theta(z\mid x,c).
\end{aligned}
$$

The prior predicts plausible latent values from the visible face. The encoder can narrow them down after seeing the mouth. A standard normal prior independent of $c$ is also possible, with the decoder receiving $c$ directly.

**Theorem 5.1 (Conditional ELBO).** For fixed $c$ and a finite positive conditional likelihood, provided the KL terms are finite,

$$
\begin{aligned}
&\log p_\theta(x\mid c)\\
&\quad=\mathbb E_{q_\phi(z\mid x,c)}[\log p_\theta(x\mid Z,c)]\\
&\quad-D_{\mathrm{KL}}\!\left(q_\phi(z\mid x,c)\|p_\theta(z\mid c)\right)\\
&\quad+D_{\mathrm{KL}}\!\left(q_\phi(z\mid x,c)\|p_\theta(z\mid x,c)\right).
\end{aligned}
$$

*Proof.* Bayes' rule at fixed $c$ gives

$$
\log p_\theta(x\mid c)
=\log\frac{p_\theta(x\mid z,c)\,p_\theta(z\mid c)}{p_\theta(z\mid x,c)}.
$$

Insert and subtract $\log q_\phi(z\mid x,c)$ and take the expectation under this encoder. Group the two log ratios. $\square$

The first two terms can be optimized on paired training data. The final term is the gap. Notice the different conditioning in the two KLs. Only one distribution to the right of the KL bar has seen $x$.

```algorithm
2. Training and sampling a face completion model
Input: Paired training examples $(c,x)$, a new visible crop $c_{\mathrm{new}}$ and a requested number $M$ of completions.
Output: Samples of the missing region given the new crop.
**for** each training pair $(c,x)$ **do**
  Reparameterize $z\sim q_\phi(z\mid x,c)$.
  Maximize $\log p_\theta(x\mid z,c)-D_{\mathrm{KL}}(q_\phi(z\mid x,c)\|p_\theta(z\mid c))$ with a stochastic update.
**end for**
**for** $m=1,\ldots,M$ **do**
  Draw $z_m\sim p_\theta(z\mid c_{\mathrm{new}})$.
  Draw $x_m\sim p_\theta(x\mid z_m,c_{\mathrm{new}})$.
**end for**
**return** $x_1,\ldots,x_M$.
```

For a concrete diagnostic, suppose that among examples with the same $c$, a smile occurs with probability $0.8$. A binary code recording the expression exactly needs only $-0.8\log0.8-0.2\log0.2\approx0.500$ nats of expected KL against the matching conditional prior. A fair prior charges $\log2\approx0.693$ nats. The excess pays for ignoring a predictive clue in $c$.

In general, apply Theorem 1.1 separately for each condition and average,

$$
\begin{aligned}
&\mathbb E_{X,C}D_{\mathrm{KL}}\!\left(q_\phi(z\mid X,C)\|p_\theta(z\mid C)\right)\\
&\quad=I(X;Z\mid C)\\
&\qquad+\mathbb E_C D_{\mathrm{KL}}\!\left(q_\phi(z\mid C)\|p_\theta(z\mid C)\right).
\end{aligned}
$$

If $c$ almost determines $x$, a small conditional rate is natural. If several completions remain possible, keep the crop fixed and resample the latent. To isolate the effect of the code, compare decoder means before adding observation noise.

## 6. LVAE, NVAE and VDVAE

An image has structure at many scales. A face can turn left or right. Given that pose, the eye positions are more predictable. Given those positions, a decoder still needs to choose small details around the eyelids. Can one latent group predict what the next group will need?

Number the groups in **generation order**. The first group is sampled first. Write $z_{<\ell}$ for the groups already drawn. A hierarchical VAE can use

$$
\begin{aligned}
p_\theta(x,z_{1:L})&=p_\theta(x\mid z_{1:L})
\prod_{\ell=1}^L p_\theta(z_\ell\mid z_{<\ell}),\\
q_\phi(z_{1:L}\mid x)&=\prod_{\ell=1}^L q_\phi(z_\ell\mid x,z_{<\ell}).
\end{aligned}
$$

The first prior has no parents. Each conditional may also use a deterministic state summarizing earlier groups.

**Theorem 6.1 (A rate for each group).** The negative ELBO for one image is the expected reconstruction cost plus the following sum of conditional rates. Each outer expectation uses the earlier groups drawn from $q_\phi(z_{<\ell}\mid x)$.

$$
\sum_{\ell=1}^{L}\mathbb E_{Z_{<\ell}\mid x}
D_{\mathrm{KL}}\!\left(
q_\phi(z_\ell\mid x,Z_{<\ell})\|
p_\theta(z_\ell\mid Z_{<\ell})
\right).
$$

*Proof.* Expand the logarithm of the joint encoder-to-prior ratio into a sum,

$$
\log\frac{q_\phi(z_{1:L}\mid x)}{p_\theta(z_{1:L})}
=\sum_{\ell=1}^L\log\frac{q_\phi(z_\ell\mid x,z_{<\ell})}{p_\theta(z_\ell\mid z_{<\ell})}.
$$

For each summand first integrate out all later groups. They have total conditional probability one. Integrating over $z_\ell$ yields its conditional KL. The remaining expectation is over the earlier groups drawn from the encoder. $\square$

The conditioning matters. If the first group already specifies the pose, a second group that copies it deterministically need not communicate the pose again. Its rate can be zero even when it strongly predicts the pose on its own.

### Ladder VAE · 2016

In the [Ladder Variational Autoencoder · Sønderby et al.](https://arxiv.org/abs/1602.02282), a deterministic upward pass extracts evidence from the image at several scales. In the downward pass each sampled group provides context for a prior prediction at the next level. The encoder combines this prediction with the evidence from below.

Suppose the prior for one coordinate is $\mathcal N(\mu_p,\sigma_p^2)$ and the upward network supplies a Gaussian likelihood factor centered at $\hat\mu$ with variance $\hat\sigma^2$. Multiply the factors and normalize.

**Lemma 6.2 (Precision-weighted fusion).** The resulting Gaussian has

$$
\sigma_q^2=\frac{1}{\sigma_p^{-2}+\hat\sigma^{-2}},\quad
\mu_q=\frac{\mu_p/\sigma_p^2+\hat\mu/\hat\sigma^2}
{\sigma_p^{-2}+\hat\sigma^{-2}}.
$$

*Proof.* The log product, up to a constant, is

$$
-\tfrac12\big(\sigma_p^{-2}+\hat\sigma^{-2}\big)z^2+
\big(\mu_p/\sigma_p^2+\hat\mu/\hat\sigma^2\big)z.
$$

Completing the square gives both parameters. $\square$

<!-- figure: ladder-fusion | When the image disagrees with the prior | The top-down prediction is centered at −1 and the image evidence at +1. Narrowing the evidence increases its precision. The combined distribution can be narrower than either input. Each curve is normalized for display. -->

### NVAE · 2020

[NVAE · Vahdat & Kautz](https://arxiv.org/abs/2007.03898) builds a deep multiscale hierarchy with depthwise separable convolutions in the generative network and spectral regularization for stability. One particularly useful idea is to predict a correction to the conditional prior. For one Gaussian coordinate, the encoder outputs a mean offset $\Delta\mu$ and a positive scale multiplier $\Delta\sigma$,

$$
q=\mathcal N\!\left(\mu_p+\Delta\mu,\;(\sigma_p\Delta\sigma)^2\right).
$$

Substitute into the Gaussian KL against $\mathcal N(\mu_p,\sigma_p^2)$,

$$
D_{\mathrm{KL}}(q\|p)=\tfrac12\left[
\frac{(\Delta\mu)^2}{\sigma_p^2}+(\Delta\sigma)^2-1-2\log\Delta\sigma\right].
$$

When the image adds no new evidence, predicting $(0,1)$ suffices, even if the prior changes with every parent draw. Unlike the product in Lemma 6.2, this parameterization also allows the posterior to become wider than the prior.

### VDVAE · 2020 preprint

[Very Deep VAE · Child](https://arxiv.org/abs/2011.10650) asks what happens when we increase **stochastic depth**. Adding ten deterministic residual blocks between two random draws still gives two stochastic groups. VDVAE makes many successive draws, including multiple draws at the same spatial resolution. Its [decoder blocks](https://github.com/openai/vdvae/blob/main/vae.py) update a shared state using a conditional prior and a sampled latent. During inference the encoder supplies features at the matching resolution.

Why connect this to autoregressive models? For discrete pixels, imagine one group per pixel. Let the encoder copy pixel $x_\ell$ exactly into $z_\ell$ and let the final decoder copy all groups back. The distortion vanishes and the KL in group $\ell$ reduces to $-\log p_\theta(x_\ell\mid x_{<\ell})$. Their sum is the autoregressive negative log likelihood. This limiting construction explains the connection. A practical VDVAE uses learned, parallel groups of features.

```algorithm
3. One ancestral pass through a hierarchical VAE
Input: Conditional priors, an image decoder and optionally an image $x$ for inference.
Output: A sample in generation mode or a negative ELBO estimate in inference mode.
If inferring, compute the upward features of $x$ once and set the accumulated rate to zero.
**for** $\ell=1,\ldots,L$ **do**
  Compute $p_\theta(z_\ell\mid z_{<\ell})$ from the current downward state.
  In generation mode, sample $z_\ell$ from this prior.
  In inference mode, form $q_\phi(z_\ell\mid x,z_{<\ell})$, add its KL against the prior and draw $z_\ell$ from it.
  Update the downward state with $z_\ell$.
**end for**
In generation mode, draw an image from $p_\theta(x\mid z_{1:L})$.
In inference mode, return the accumulated rate minus $\log p_\theta(x\mid z_{1:L})$.
```

To find out what early groups control, keep the first few draws fixed and regenerate all subsequent groups from their conditional priors. Repeat at several cutoffs. Whether pose stabilizes before texture is an empirical question. The factorization alone does not assign a meaning to each layer.

## 7. Two-Stage VAE

Suppose the model reconstructs held-out faces convincingly, but new faces drawn from the prior look poor. The first question to ask is whether the decoder sees the same kinds of codes during training and generation.

For reconstruction the codes come from $q_\phi(z)$. For generation they come from $p(z)$. In one dimension, imagine half the training codes concentrate around $-3$ and half around $+3$, with unit variance within each cluster. A standard normal prior places about $68\%$ of its draws between $-1$ and $1$. The aggregate puts only about $2.3\%$ there. The decoder has little experience with the very codes we sample most often.

<!-- figure: prior-mismatch | Where does the decoder get its inputs? | The dashed curve shows the training codes. Move the two centers of the sampling distribution apart. The shaded interval is the region between −1 and 1. The readouts compare how often the two distributions visit it. -->

### What would the best prior be?

**Lemma 7.1 (The cost of a mismatched prior).** Hold the encoder and decoder fixed. Replacing $p(z)$ with the aggregate $q_\phi(z)$ improves the average ELBO by exactly $D_{\mathrm{KL}}(q_\phi(z)\|p(z))$, assuming finite costs.

*Proof.* Only the expected log prior changes. The difference is

$$
\mathbb E_{X,Z}\log\frac{q_\phi(Z)}{p(Z)}
=\mathbb E_{Z\sim q_\phi(z)}\log\frac{q_\phi(Z)}{p(Z)}.
$$

This is the stated divergence. No other prior can give a larger improvement, by Theorem 1.1 and nonnegativity of the remaining mismatch. $\square$

We could sample the aggregate exactly by picking a training image and running the encoder. That would require retaining the data and repeating the first encoding step at generation time. Can we learn a sampler for this distribution?

### Fitting a model to the codes

The [Two-Stage VAE · Dai & Wipf, 2019](https://arxiv.org/abs/1903.05789) treats draws from the first encoder as a new dataset. Freeze the first model. Train a second VAE with latent $U$, prior $p(u)$ and decoder $p_\psi(z\mid u)$. Its marginal

$$
p_\psi(z)=\int p_\psi(z\mid u)p(u)\,\mathrm du
$$

is the new sampling distribution for the first decoder. To fit it, the second encoder $q_\lambda(u\mid z)$ optimizes the usual bound on $\log p_\psi(z)$,

$$
\mathbb E_{Z\sim q_\phi(z)}\!\left[
\begin{aligned}
&\mathbb E_{q_\lambda(u\mid Z)}\log p_\psi(Z\mid U)\\
&-D_{\mathrm{KL}}(q_\lambda(u\mid Z)\|p(u))
\end{aligned}
\right].
$$

```algorithm
4. Learn a second-stage sampler
Input: Trained first-stage encoder and decoder, images $x_i$ and a fresh VAE for codes.
Output: A sampler for face images.
Freeze the first encoder and decoder.
**while** fitting the second VAE **do**
  Draw a batch of $x_i$ and sample $z_i\sim q_\phi(z\mid x_i)$.
  Update the second VAE on the batch of $z_i$ using its own ELBO.
**end while**
Draw $u\sim p(u)$, then $z\sim p_\psi(z\mid u)$, then $x\sim p_\theta(x\mid z)$.
**return** $x$.
```

Sampling the first encoder matters. Replacing its draws with means deletes the within-image variance and changes the distribution seen by the second stage. The final generative chain $U\to Z\to X$ looks much like a two-level hierarchy. The training procedure distinguishes them. In Section 6 the image loss can reshape every level. Here the second stage fits a fixed distribution of codes.

### A limit on what the second stage can repair

Suppose the first encoder returns the same distribution for every image. Its aggregate could already match the prior perfectly. Fitting that distribution more accurately would recover no information about the missing smile. Even with an informative code, the second VAE has its own approximation gap, so Lemma 7.1 describes an ideal improvement.

A useful controlled comparison is to draw one batch of codes from the original prior, another from the fitted prior and a third by encoding unrelated held-out images. Run all three through the same frozen decoder. If even the third batch looks poor, inspect the first stage before increasing the capacity of the second.

## 8. VQ-VAE and Discrete Codes

Can we give each image region an address in a learned dictionary? In [VQ-VAE · van den Oord, Vinyals & Kavukcuoglu, 2017](https://arxiv.org/abs/1711.00937), the encoder produces a grid of vectors. At each site a **vector quantizer** replaces the current vector by its nearest entry in a codebook $e_1,\ldots,e_K$.

For one site let $h$ be its encoder output. The index and the decoder input are

$$
k^*=\arg\min_{1\le k\le K}\|h-e_k\|^2,\qquad z_q=e_{k^*}.
$$

Break ties by the smallest index. The decoder receives an entire grid of these selected vectors. One index in isolation need not correspond to a recognizable patch, since the decoder can use neighboring sites.

<!-- figure: quantize | A continuous input and a discrete answer | Drag the encoder output across a cell boundary, or use the sliders. The dashed segment connects it to the selected embedding. Inside a cell the decoder input stays fixed, no matter how far the encoder output moves. -->

### Where did the KL go?

**Lemma 8.1 (Uniform categorical prior).** Suppose an image has $M$ sites and its encoder deterministically selects one index per site. For an independent uniform prior over $K$ choices at each site, the KL for the complete grid is $M\log K$.

*Proof.* A given image assigns mass one to a single index grid. The prior assigns that grid probability $K^{-M}$. In the discrete KL sum the only nonzero term is $\log(1/K^{-M})=M\log K$. $\square$

This cost is constant even if all images select exactly the same grid. In that extreme $I(X;Z)=0$ and the entire cost is aggregate mismatch. With $K=512$ and a $16\times16$ grid, fixed-length indices occupy $256\times9=2304$ bits per image. A learned prior can use dependencies to assign shorter ideal codelengths to common grids.

### Getting a gradient across a cell boundary

For fixed embeddings the selected vector is locally constant almost everywhere as a function of $h$. Its true derivative gives no useful training signal to the encoder. Write $\operatorname{sg}(v)$ for a copy of $v$ whose gradient is stopped. Use the straight-through expression

$$
z_{\mathrm{st}}=h+\operatorname{sg}(e_{k^*}-h).
$$

In the forward pass it equals the selected vector. Backpropagation treats its derivative with respect to $h$ as the identity. This is a **biased surrogate gradient**. For a single site the three loss contributions are

$$
\begin{aligned}
&-\log p_\theta(x\mid z_{\mathrm{st}})\\
&\quad+\|\operatorname{sg}(h)-e_{k^*}\|^2
+\beta_{\mathrm{commit}}\|h-\operatorname{sg}(e_{k^*})\|^2 .
\end{aligned}
$$

The decoder term is evaluated once per image, with embedding and commitment costs accumulated over sites. The middle term moves the selected embedding toward the encoder output. The last term discourages the encoder from drifting away. Its coefficient plays a different role from $\beta$ in Section 2.

For example, at $h=1.4$, $e_{k^*}=1$ and $\beta_{\mathrm{commit}}=0.25$, the codebook gradient is $-0.8$ and the commitment gradient on the encoder is $0.2$. A descent step brings the two values closer from opposite sides.

```python
def quantize(h, codebook, commitment=0.25):
    # h: [batch, height, width, channels], codebook: [K, channels]
    flat = h.reshape(-1, h.shape[-1])
    with torch.no_grad():
        dist = (flat.square().sum(1, keepdim=True)
                + codebook.square().sum(1)
                - 2 * flat @ codebook.T)
        ids = dist.argmin(dim=1)

    selected = codebook[ids].reshape_as(h)
    table_loss = (h.detach() - selected).square().sum(-1).mean()
    commit_loss = (h - selected.detach()).square().sum(-1).mean()
    z = h + (selected - h).detach()
    return z, ids.reshape(h.shape[:-1]), table_loss + commitment * commit_loss
```

Here the auxiliary terms are averaged over sites. Pass `z` to the decoder, and add the returned auxiliary cost to a consistently scaled reconstruction loss. The embedding lookup stays outside `no_grad` so the table can learn.

### Who generates the indices?

Freeze the tokenizer, flatten the grid in a specified order and train a prior by maximizing

$$
\log p_\psi(k_1,\ldots,k_M)
=\sum_{i=1}^M\log p_\psi(k_i\mid k_{<i}).
$$

The original image model uses a PixelCNN prior. To sample, predict indices in order, look up the embeddings and decode the grid. This resembles the two-stage procedure of Section 7, except that now the second model predicts categorical choices.

Measure the empirical fraction of assignments to each entry, say $\pi_k$. The usage perplexity $\exp(-\sum_k\pi_k\log\pi_k)$ ranges from one to $K$. It detects unused entries, but cannot tell whether the next index is predictable from earlier ones. A repeated checkerboard can use two symbols equally often and still be completely predictable after its first tile.

## 9. VQGAN and Perceptual Quality

Consider a single row of pixels crossing a fine strand of hair. There are two plausible locations for it, one pixel apart. Under squared error the best deterministic prediction is their average. That average can be a pair of faint streaks, even if no training image contains such a pair.

<!-- figure: texture-average | Two textures and their pixelwise average | The two possible textures have opposite phase. The textures are equally likely and each pixel is either zero or one. The conditional mean minimizes expected squared error. Move the slider toward either texture to recover local contrast and see how much squared error this costs. -->

[VQGAN · Esser, Rombach & Ommer, 2021](https://arxiv.org/abs/2012.09841) keeps the discrete grid and changes the training signal for the tokenizer. A feature loss compares perceptual structure. A patch discriminator learns to distinguish real local image statistics from reconstructed ones. A transformer subsequently models dependencies among the discrete indices.

### Separating the two optimizations

Let $\hat x$ be the reconstruction and $s(x)$ the score of a discriminator patch. Expectations below also average over patches. One hinge-loss implementation trains the discriminator to minimize

$$
\mathbb E\!\left[\max(0,1-s(x))+\max(0,1+s(\hat x))\right].
$$

Detach the reconstruction during this step. In the tokenizer update, hold the discriminator weights fixed but let the gradient flow through its input. A schematic version of the [authors' implementation](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py) minimizes

$$
\begin{aligned}
&\underbrace{\mathbb E\!\left[\|x-\hat x\|_1+\lambda_{\mathrm{perc}}
\,\mathrm{LPIPS}(x,\hat x)\right]}_{\text{reconstruction and perceptual cost}}\\
&\quad+\text{quantization costs}
-\lambda_{\mathrm{adv}}\mathbb E[s(\hat x)] .
\end{aligned}
$$

LPIPS compares activations of a pretrained network. The adversarial term rewards reconstructions that the patch discriminator scores highly. A common adaptive choice balances gradient norms at the decoder's last layer. Divide the reconstruction and perceptual gradient norm by the adversarial gradient norm plus a small constant, clip the ratio and detach it before weighting the update. This helps when the two losses have incomparable units.

```algorithm
5. From a VQGAN tokenizer to a generative model
Input: Training images, an encoder, a codebook, a decoder, a patch discriminator and a transformer.
Output: An image sampler.
**while** training the tokenizer **do**
  Encode, quantize and decode a minibatch to obtain reconstructions.
  Update the discriminator on real images and detached reconstructions once adversarial training starts.
  Update the tokenizer using reconstruction, perceptual, quantization and active adversarial terms.
**end while**
Freeze the tokenizer and encode images into grids of indices.
Train the transformer to predict each next index from its predecessors.
Sample an index sequence, restore the spatial grid, look up embeddings and decode.
```

The grid resolution affects the prior's computational cost. For $256\times256$ images, downsampling each axis by 16 leaves 256 tokens. Downsampling by 8 leaves 1,024. A full attention matrix then has sixteen times as many entries. A stronger tokenizer can make a coarser grid useful, at the risk of discarding details or synthesizing plausible replacements.

A sharp eyelash may be in the wrong place. If the question concerns fidelity to a particular face, compare the reconstruction with the original. If the question concerns realism, inspect independent samples as well. The perceptual and adversarial objective has no general interpretation as a bound on image log likelihood.

## 10. VA-VAE and Feature Alignment

Suppose we replace the transformer over discrete indices with a diffusion model over continuous latent arrays. We can often improve reconstruction by increasing the number of channels per spatial site. Will a generator of fixed size find these wider codes easier to learn?

Take a code and apply an invertible transformation to it. Undo that transformation at the start of the decoder. Every reconstruction stays identical, but a simple distribution of codes can become a thin, curved distribution like the one in Section 4. **Reconstruction alone leaves the geometry of the codes undetermined.**

[VA-VAE · Yao, Yang & Wang, 2025](https://arxiv.org/abs/2501.01423) stands for Vision Foundation Model Aligned VAE. The encoder remains trainable. A frozen vision model supplies a reference for the organization of features while the autoencoder learns to reconstruct images. The authors call the additional training term the VF loss.

### What should two patches have in common?

Consider an image with $N$ matched spatial positions. Write $z_i$ for the trainable latent at position $i$ and $f_i$ for the frozen reference feature there. A learned linear map $W$ projects a latent into the reference feature dimension. Write $\cos(a,b)$ for cosine similarity between two nonzero vectors.

The first penalty checks whether corresponding features point in similar directions,

$$
\frac1N\sum_i \max\!\left(0,\ 1-m_1-\cos(Wz_i,f_i)\right).
$$

If $m_1=0.1$, a similarity of $0.92$ is close enough. A similarity of $0.7$ incurs a penalty of $0.2$. The margin leaves some room for details useful to the decoder.

The second penalty compares the relationships between positions within the same image,

$$
\frac{1}{N^2}\sum_{i,j}\max\!\left(0,\
\left|\cos(z_i,z_j)-\cos(f_i,f_j)\right|-m_2\right).
$$

If the reference sees the two eye regions as similar to each other and different from the background, the latent grid is encouraged to preserve that pattern. Both cosine matrices have shape $N\times N$, even if the original feature dimensions differ.

**Lemma 10.1 (What a pairwise loss cannot see).** A common orthogonal transformation of all latent vectors leaves the pairwise penalty unchanged.

*Proof.* For $U^\top U=I$, $(Uz_i)^\top(Uz_j)=z_i^\top z_j$ and $\|Uz_i\|=\|z_i\|$. All pairwise cosine similarities are therefore unchanged. $\square$

With a fixed identity projection, a common rotation can change the first penalty. In the full model, a learnable projection can itself absorb a common rotation by changing $W$ to $WU^\top$. Alignment need not determine a unique latent basis.

<!-- figure: feature-alignment | Do matching relationships imply matching directions? | Two reference features are perpendicular. Here the projection is fixed to the identity and both margins are 0.1. Rotate both learned vectors together, then rotate the second one alone. The readouts average over the two positions and all four ordered pairs. -->

```python
def alignment_losses(z, reference, project, m1, m2):
    # Matched grids flattened to [batch, sites, channels].
    normalize = torch.nn.functional.normalize
    teacher = normalize(reference.detach(), dim=-1)
    student = normalize(project(z), dim=-1)
    point = (1 - m1 - (student * teacher).sum(-1)).relu().mean()

    latent = normalize(z, dim=-1)
    pairs = latent @ latent.transpose(-1, -2)
    target = teacher @ teacher.transpose(-1, -2)
    relation = ((pairs - target).abs() - m2).relu().mean()
    return point, relation
```

The paper balances the combined alignment term against reconstruction using gradient norms at the encoder's last convolution and a tunable multiplier. Compare this with the decoder-side balancing in Section 9. Here the question is how strongly the teacher may move the encoder. The feature matrices also have a computational cost. Doubling the grid width and height multiplies their number of entries by sixteen.

The frozen teacher can be removed when using the trained tokenizer. A separate generator still has to learn the distribution of its latents. The paper pairs VA-VAE with LightningDiT. To study the effect of alignment itself, keep the generator architecture and its training budget fixed.

## 11. RAE and Latent Diffusion

What if we simply keep the pretrained representation and train a decoder for it? In the [Representation Autoencoder · Zheng et al., 2025](https://arxiv.org/abs/2510.11690), a frozen encoder such as DINO, SigLIP or MAE supplies the actual feature tokens. A decoder learns to reconstruct the image from those tokens. Compare the role of the pretrained model in the two approaches.

- **VA-VAE.** The pretrained network guides a separate trainable encoder through an alignment loss.
- **RAE.** The pretrained network is the encoder. Its output is the representation the generator must learn.

The abbreviation also appears in [Regularized Autoencoders · Ghosh et al.](https://arxiv.org/abs/1903.12436), where a deterministic autoencoder is regularized and a density is fitted to its codes after training. Here RAE refers to the representation autoencoder.

### What information can the decoder recover?

Suppose the frozen encoder maps two portraits to exactly the same representation. Every deterministic decoder then returns the same reconstruction for both. Under squared error the best prediction is their conditional mean. A perceptual decoder can supply plausible missing detail, but the code cannot tell us which detail belonged to the original.

There is also a second problem. A decoder trained only on clean encoder outputs may fail on nearby points sampled by an imperfect generator. The RAE authors perturb features during decoder training, adding Gaussian noise with a randomly sampled scale. The following calculation explains why local sensitivity matters.

**Lemma 11.1 (Noise augmentation for a linear decoder).** Let $\epsilon\sim\mathcal N(0,I)$ and hold $x,z$ and the noise scale $\sigma$ fixed. For a decoder $z\mapsto Az+b$,

$$
\begin{aligned}
&\mathbb E_\epsilon\|x-A(z+\sigma\epsilon)-b\|^2\\
&\quad=\|x-Az-b\|^2+\sigma^2\|A\|_F^2.
\end{aligned}
$$

*Proof.* Expand the square. The cross term vanishes since $\mathbb E\epsilon=0$. The remaining noise term is

$$
\sigma^2\mathbb E[\epsilon^\top A^\top A\epsilon]
=\sigma^2\operatorname{tr}(A^\top A)=\sigma^2\|A\|_F^2.
$$

$\square$

This is exact for the stated linear decoder and loss. In a nonlinear decoder the local Jacobian describes the first-order response to noise. Curvature can also affect the expected error.

### A generator for the feature tokens

A representation autoencoder by itself reconstructs inputs. To generate a fresh image, fit a model to the frozen features. Here is a simple straight-line [flow matching](https://arxiv.org/abs/2210.02747) construction. Normalize the clean tokens $z$ using fixed training statistics and draw independent standard Gaussian noise $\epsilon$ of the same shape. Use the convention that $t=0$ is clean and $t=1$ is noise.

$$
z_t=(1-t)z+t\epsilon,\qquad \frac{\mathrm d z_t}{\mathrm dt}=\epsilon-z.
$$

A diffusion transformer (DiT) can learn a velocity field by minimizing

$$
\mathbb E_{z,\epsilon,t}\!\left[\|v_\theta(z_t,t)-(\epsilon-z)\|^2\right].
$$

Many pairs $(z,\epsilon)$ can pass through the same point. Squared error trains the network toward the **conditional mean velocity** at that point. How can one velocity represent many paths crossing the same point?

**Lemma 11.2 (Transport by the mean velocity).** Let $Z_t=(1-t)Z+t\epsilon$ have finite first moments. For each time $t$ use the velocity $v(z,t)=\mathbb E[\epsilon-Z\mid Z_t=z]$. For every smooth compactly supported test function $g$,

$$
\frac{\mathrm d}{\mathrm dt}\mathbb E[g(Z_t)]
=\mathbb E[\nabla g(Z_t)^\top v(Z_t,t)].
$$

*Proof.* The gradient is bounded. Integrability of $\|\epsilon-Z\|$ allows differentiation under the expectation. The chain rule gives $\mathbb E[\nabla g(Z_t)^\top(\epsilon-Z)]$. Condition on $Z_t$. The gradient is then fixed and the conditional expectation of the remaining factor is precisely $v(Z_t,t)$. $\square$

This is the weak form of the continuity equation. When the velocity is regular enough for the corresponding transport problem to have a unique solution, integrating the field reproduces the same marginal distributions. Individual trajectories may differ from the straight training paths. At generation time integrate in reverse, starting from noise.

```algorithm
6. A first-order sampler in representation space
Input: Trained velocity field, number of steps $S$, feature normalization statistics and decoder.
Output: A generated image.
Draw $z_1$ from the standard Gaussian with the shape of the feature grid.
**for** $i=S,S-1,\ldots,1$ **do**
  $t\gets i/S$.
  $z_{t-1/S}\gets z_t-v_\theta(z_t,t)/S$.
**end for**
Undo feature normalization on $z_0$ and pass the result to the decoder.
```

The minus sign follows from the direction of time. In the one-dimensional check $z=2$, $\epsilon=-1$, the straight path has velocity $-3$. A reverse step of size $0.1$ moves from $-1$ to $-0.7$, toward the clean point. This sampler illustrates the integration direction. Accuracy also depends on the learned field and the numerical solver.

```python
def velocity_loss(model, z, t):
    # z: normalized features [batch, sites, channels], t: [batch]
    noise = torch.randn_like(z)
    time = t[:, None, None]
    noisy = (1 - time) * z + time * noise
    target = noise - z
    return (model(noisy, t) - target).square().mean()
```

Although both methods use the word flow, Section 4 transforms a variational posterior and tracks a density via Jacobians. Here the velocity field generates fresh features. Algorithm 6 can sample without evaluating the feature density.

### Why width changes the training problem

A $16\times16$ grid with 16 channels has $4{,}096$ scalar entries. The same grid with 768 channels has $196{,}608$. The attention sequence length is unchanged, yet each token has 48 times as many coordinates.

The [RAE experiments](https://rae-dit.github.io/) study model width relative to token width and use a shallow, wide transformer head to predict the velocity. They also shift the training time distribution according to the effective input dimension. For base dimension $n$ and target dimension $m$ the time shift is

$$
t'=\frac{\sqrt{m/n}\,t}{1+(\sqrt{m/n}-1)t}.
$$

For the example above, $t=0.5$ maps to about $0.874$. With our convention, more weight falls on noisier states. The endpoints stay fixed.

<!-- figure: noise-schedule | Same token count, different noise levels | Keep a 16 × 16 grid and change the number of channels per token. The reference has 16 channels. The diagonal is the identity schedule. The dot shows the shifted time for one base draw. -->

Noise in this section has two jobs. Small perturbations during decoder training help the decoder tolerate errors near clean features. The full path to Gaussian noise trains a generator that can start without a face at all.

## 12. Which Experiment Should We Run?

Return to the two portraits. Both models earned the same ELBO. We can tell them apart in a single intervention. Encode the smiling portrait repeatedly, then replace its codes with codes from the other portrait. Examine the distribution of decoded expressions. The perfect encoder switches the smile every time. The collapsed model still flips a fair coin.

In a larger dataset we can make the same kind of controlled comparisons. Change one part of the computation and keep the others fixed.

### Does the image influence the output?

- Shuffle latent codes across a batch and compare reconstruction costs. For a CVAE, shuffle within the same condition where possible. Measure rate alongside the cost change using Section 1 and Section 5.
- For a hierarchy, shuffle or resample one group at a time while respecting its parents. Compare the effects with its conditional KL from Section 6.
- For discrete tokens, check usage and next-token predictability separately. A full codebook can still encode a repetitive pattern.

### Is inference the limiting factor?

- Fix the generative model. Compare the one-sample bound with estimates of the importance-weighted bound across several independent batches. Include uncertainty across batches. A large reproducible improvement motivates a closer look at the posterior.
- At the same evaluation budget, try a flow encoder and inspect the distribution of normalized weights. An apparently stable estimate can still miss a rare mode that every proposal failed to visit.

### Can we generate the codes the decoder expects?

- Compare reconstructions, outputs from fresh prior draws and outputs from a fitted second stage using the same decoder. Section 7 isolates prior mismatch.
- For a discrete tokenizer, evaluate perceptual quality and the transformer's held-out index cross-entropy. Section 9 explains why a sharper reconstruction can change the task faced by the prior.
- For a continuous tokenizer, compare reconstruction quality, sensitivity to small feature perturbations and independent samples at matched generator cost. Section 10 and Section 11 give two ways to use pretrained features.

### Which quantities are comparable?

An ordinary VAE, a hierarchical VAE and a VAE with posterior flows can all optimize lower bounds on the same image log likelihood when they use the same observation model. IWAE changes the bound. A CVAE conditions on additional information. Changing $\beta$ changes the price assigned to the rate. A token prior scores indices, and a velocity loss measures a regression error in feature space. Before comparing two numbers, write down **what random variable was scored, what information was given and which distribution supplied the sample**.

[Return to the first lecture](/teaching/vae/) or [revisit the two portraits](#same-elbo).
