# The price of withholding the posterior

Fix a context, positive distributions $p,q$ on a finite alphabet and nonempty groups $U,S$ with $p_i=rq_i$ on $U$. Write $u=q(U), a=p(U)=ru, 0<\rho<1$. A rule receives the local pre-target weight $w\in[0,1]$ and returns a specialist distribution $s$ satisfying $(1-w)q_i+ws_i\ge\rho q_i$ for each outside symbol. Its distortion is $D(s\|p)$ in nats. The floor is imposed on the local mixture. The context and fitted distributions remain fixed throughout the comparison.

## Sharp information bound

Put $c(0)=0$, $c(w)=\max\{0,1-(1-\rho)/w\}$ for positive $w$, and define
$$
 b(w)=\max\{a,u c(w)\}, \qquad F(w)=d(b(w)\|a),\qquad B=F(1),
$$
where $d$ is binary relative entropy. The unique optimum $s_w$ places mass $b(w)$ on $U$, retaining both conditionals of $p$. If at most $K\ge1$ distinct corrected distributions may be used for this context, then
$$
 \inf_{\substack{\text{feasible }g\\ \lvert\mathrm{range}(g)\rvert\le K}}
 \sup_{0\le w\le1}\{D(g(w)\|p)-F(w)\}=B/K.
$$
No restriction to mass rescaling, monotone selection, or interval partitions is imposed on the competing rules. The menu may depend on the context. A rule using only a message about $w$ with at most $K$ possible values is an equivalent formulation.

For $K=1$, every posterior-independent feasible specialist incurs at least $B-F(w)$ excess distortion at each weight. The fixed floor attains this bound simultaneously. The minimum excess is strictly positive exactly when $r<\rho$ and $w<1$. When $r\ge\rho$, the unaltered specialist is optimal for every weight.

## Proof

Summing the outside inequalities gives $s(U)\ge uc(w)$. For mass $b=s(U)$, the KL chain rule gives the binary divergence plus two nonnegative conditional divergences. The binary divergence increases for $b>a$; the proposed conditional-preserving solution is coordinatewise feasible since $p(\cdot\mid U)=q(\cdot\mid U)$. This proves the claimed minimum, unique by strict convexity. A rule independent of $w$ must work at $w=1$, and the specialist for that weight works throughout by convexity. Strictness follows because $c(w)<\rho$ for $w<1$ and the binary divergence increases strictly above $a$.

Continuity and monotonicity give $F([0,1])=[0,B]$. If the worst excess is $\epsilon$, an output with distortion $z$ can be used only for weights with $F(w)\in[z-\epsilon,z]$. At most $K$ such intervals cover $[0,B]$, forcing $K\epsilon\ge B$. Conversely, for $B>0$, take the largest $w_j$ with $F(w_j)=jB/K$, $1\le j\le K$. Use $s_{w_j}$ at the first endpoint with $w\le w_j$. The feasible sets are nested, hence this is safe and costs at most $B/K$ above optimum, including on the initial plateau. If $B=0$ take $s=p$. This proves equality. The same lower bound holds for random selection from a common finite menu with almost sure feasibility and expected distortion, since selecting the cheapest feasible member can only improve it.

## Interpretation and boundaries

Each additional bit of posterior information halves the minimax excess when the menu may be tailored to the context. This counts possible **outputs** at fixed $p,q$, not the arithmetic required to design or index them. A compulsory unaltered option reserved for the zero-cost plateau changes the menu budget. The theorem concerns specialist distortion at one context, not realised loss, task accuracy, efficiency or a uniform lower bound over a restricted set of reachable weights. For a known interval $[l,h]$ the identical proof gives $(F(h)-F(l))/K$. For protection of the final issued prediction alone at known $v$, the effective weight is $vw$, a different feasible set.

## Relation to prior work

The derivation uses [Csiszár's I-projection framework](https://doi.org/10.1214/aop/1176996454). [Robinson and Herbster (2021)](https://papers.nips.cc/paper/2021/hash/3e9f7c16bd1cdea78f8e2eea72dfdfbe-Abstract.html) project expert weights under lower bounds. [Orseau, Lattimore and Legg (2017)](https://proceedings.mlr.press/v76/orseau17a.html) analyse expert mixtures under log loss. Here the constrained object is a specialist distribution, and the bound concerns its dependence on the posterior. The covering argument is elementary one-sided scalar quantisation. No priority claim is made for KL projection or scalar quantisation.
