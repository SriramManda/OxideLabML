# Governing Equations and Mathematical Formulation

## 1. Isoconversional Thermogravimetric Kinetics

For non isothermal mass loss at constant heating rate $\beta = dT/dt$:

$$\frac{d\alpha}{dT} = \frac{A}{\beta} \exp\left(-\frac{E_a}{RT}\right) f(\alpha)$$

* **Kissinger peak method:**
  $$\ln\left(\frac{\beta}{T_p^2}\right) = \ln\left(\frac{A R}{E_a}\right) - \frac{E_a}{R T_p}$$
* **Ozawa Flynn Wall (OFW, Doyle approximation):**
  $$\ln(\beta) = \text{const} - 1.052 \frac{E_a(\alpha)}{R T_\alpha}$$
* **Kissinger Akahira Sunose (KAS):**
  $$\ln\left(\frac{\beta}{T_\alpha^2}\right) = \text{const} - \frac{E_a(\alpha)}{R T_\alpha}$$
* **Friedman differential method:**
  $$\ln\left(\beta \frac{d\alpha}{dT}\right) = \ln\big(A(\alpha) f(\alpha)\big) - \frac{E_a(\alpha)}{R T_\alpha}$$
* **Coats Redfern mechanism screening:** evaluates `F1`, `F2`, `A2`, `A3`, `R3`, and `D3` integral functions $g(\alpha)$ ranked via corrected Akaike information criterion (`AICc`).

## 2. Phase Transformation and Grain Growth

* **JMAK (Avrami) equation:**
  $$\chi(t, T) = 1 - \exp\Big(-\big(k_0 \exp(-E_a / RT) \, t\big)^n\Big)$$
* **Solid state grain growth with dopant solute drag and biopolymer pore pinning:**
  $$d^m - d_0^m = \frac{k_0}{f_{\mathrm{drag}} (1 + \gamma P_{\mathrm{pin}})} \, t \exp\left(-\frac{Q_g}{RT}\right)$$
* **Semiconductor thermal budget integral:**
  $$\Theta = \int_0^t \exp\left(-\frac{E_{\mathrm{diff}}}{k_B T(\tau)}\right) d\tau$$

## 3. Point Defect Thermodynamics (Kröger Vink)

For acceptor doped oxygen deficient oxides:

$$2[V_{\mathrm{O}}^{\bullet\bullet}] + p = n + [A'], \qquad np = K_i(T), \qquad n^2 [V_{\mathrm{O}}^{\bullet\bullet}] p(\mathrm{O}_2)^{1/2} = K_{\mathrm{red}}(T)$$

Solved across oxygen partial pressures $p(\mathrm{O}_2)$ by bisection in log carrier density to generate Brouwer diagrams.

## 4. XRD Microstructure and Optical Band Gap

* **Bragg spacing:** $d_{hkl} = \lambda / (2\sin\theta)$
* **Spurr Myers rutile fraction:** $f_R = 1 / (1 + 0.8 I_{A(101)} / I_{R(110)})$
* **Scherrer crystallite size:** $D = K\lambda / (\beta_{\mathrm{corr}} \cos\theta)$ with $\beta_{\mathrm{corr}} = \sqrt{\beta_{\mathrm{obs}}^2 - \beta_{\mathrm{inst}}^2}$
* **Williamson Hall uniform deformation model:** $\beta_{\mathrm{corr}}\cos\theta = K\lambda/D + 4\varepsilon\sin\theta$
* **Tauc optical relation:** $(\alpha h\nu)^n = B(h\nu - E_g)$ with $n = 1/2$ (indirect allowed) or $n = 2$ (direct allowed), paired with Urbach tail fitting $\ln\alpha \propto h\nu / E_u$.

## 5. Physics Informed ML, Uncertainty, and Bayesian Optimization

* **Gaussian Process surrogate:** Matérn 5/2 kernel plus `WhiteKernel` returning calibrated posterior mean $\mu(x)$ and variance $\sigma^2(x)$, scored with `RMSE`, `R2`, `PICP95`, and `NLPD`.
* **KernelSHAP efficiency enforcement:** weighted ridge regression on coalition masks projected so $\phi_0 + \sum_j \phi_j = f(x)$ holds exactly for each explained sample.
* **ParEGO multi objective Bayesian Optimization:** samples scalarization weights $w \in [0.35, 0.85]$ balancing performance score against thermal budget savings, maximizing Expected Improvement (`EI`) and reporting exact 2D Pareto hypervolume.
