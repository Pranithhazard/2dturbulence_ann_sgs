# Documentation

## Original paper

**A data-driven approach to model enstrophy transfers in large eddy simulation of forced two-dimensional turbulence**  
A. S. P. Ayapilla, Y. Hattori, *Physics of Fluids*, 35(7): 075116 (2023).  
[Link to journal](https://pubs.aip.org/aip/pof/article-abstract/35/7/075116/2901753/A-data-driven-approach-to-model-enstrophy)

---

## Objectives and key results

- **Objective:** use shallow ANNs to model subgrid-scale (SGS) terms in 2-D turbulence, incorporating physics of the enstrophy cascade.  
- **Compare two frameworks:**  
  - Learning the **subgrid vorticity transport vector** σ.  
  - Learning the **subgrid forcing** P.  
- **Key results:**  
  - At filter width ΔF = 16ΔDNS both frameworks learn well; performance degrades at ΔF = 32ΔDNS.  
  - In LES, forcing-clipping (dissipative adjustment) stabilizes large-ΔF runs.  
  - σ1 (fewer inputs) often matches or outperforms σ2 in a-priori tests; therefore σ1 was chosen for a-posteriori LES.

---

## ANN subgrid models (inputs & targets)

Three feed-forward ANN models are used:

- **σ1 model**  
  - **Inputs (6):** first-order spatial derivatives of filtered vorticity and velocity.  
  - **Targets (2):** components of the subgrid vorticity-transport vector **r**.  

- **σ2 model**  
  - **Inputs (15):** first- and second-order derivatives of filtered vorticity and velocity.  
  - **Targets (2):** components of **r**.  

- **Source model**  
  - **Inputs (16):** filtered vorticity plus first- and second-order derivatives.  
  - **Target (1):** scalar subgrid forcing **P**.  

Training data were generated from DNS fields filtered at ΔF = 16ΔDNS and 32ΔDNS. Roughly 5×10⁵ samples were extracted, split 4:1 into training and validation. ANNs were trained with Adam (lr ≈ 1e-3), batch size 32, up to 100 epochs.

---

## Repository usage

### 1) Environment setup

```bash
# Python 3.11 recommended
python -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
# optional extras:
pip install pytorch-lightning torchmetrics
