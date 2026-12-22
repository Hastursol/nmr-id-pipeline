# nmrid: compound identification from ¹H NMR spectra

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hastursol/nmr-id-pipeline/blob/main/notebooks/colab_quickstart.ipynb)

This is the code for my senior thesis, *Machine Learning for NMR Spectroscopy: Compound Identification from ¹H NMR Spectra*. You give it a spectrum and it looks for the best match in a library of known compounds. There are four ways to search: cosine similarity, a Random Forest, a 1D CNN and a Siamese CNN.

The theory and results are in the thesis.

## Run it

You need Python 3.9 or newer. A GPU is optional.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To try it without downloading any data, use the demo. It runs on made-up compounds in 10–20 minutes and only shows that the code works.

```bash
python -m nmrid prepare    -c configs/demo.yaml
python -m nmrid experiment -c configs/demo.yaml
```

For the thesis run, download `nmrshiftdb2withsignals.sd` from [SourceForge](https://sourceforge.net/projects/nmrshiftdb2/files/data/) into `data/raw/`, then:

```bash
python -m nmrid prepare       # builds the dataset, under a minute
python -m nmrid experiment    # all experiments, about 5 hours on a 2-core CPU
```

Tables (CSV) and figures (PNG) are saved in `results/nmrshiftdb2_k300/`. The settings are in `configs/nmrshiftdb2_k300.yaml`; anything not listed there uses the defaults in `nmrid/config.py`.

The Colab notebook runs the same steps in the browser.

## How the code works

### 1. Read the database

`io_nmrshiftdb.py`, thesis 4.2

- The data comes from nmrshiftdb2, an open NMR database [1]. Each spectrum is a list of peaks, not a measured curve.
- RDKit reads the molecule and counts the protons behind each peak.
- The library has 300 compounds. Compounds with more than one spectrum are picked first, because the extra spectra are the only real test data.

### 2. Turn the peaks into a spectrum

`spectra.py`, thesis 4.2

- A spectrum is 2,000 numbers covering 0 to 12 ppm, scaled so the tallest peak is 1.
- Each peak is drawn as a Lorentzian, the usual NMR line shape, with a half-width of 0.012 ppm.

### 3. Simulate more measurements

`simulate.py`, thesis 4.2

Most compounds have only one spectrum, but a classifier needs several, so the code makes 20 slightly different copies of each. Other NMR projects use computed spectra too: HMDB added predicted ones to its database [2], and Huang et al. trained on simulated spectra [3].

| What changes | How much | Why |
|---|---|---|
| Peak positions | SD 0.005 ppm for the whole spectrum, 0.010 ppm per peak | Wei et al. measured an SD of 0.0077 ppm between real spectra [4] |
| Line width | × 0.7 to 1.5 | Huang et al. also vary it randomly [3] |
| Peak size | about 10% | integrals are never exact |
| Missing peaks | 5% chance per peak | OH and NH peaks can disappear |
| Solvent and water peaks | in 30% of spectra | common in real samples; positions from Fulmer et al. [5] |
| Noise | up to 1% of the tallest peak | Wei et al. add noise too [4] |
| Field strength | 300 to 600 MHz | peak splitting depends on it; the GISSMO library covers many fields too [6] |

The papers support the type of change. The exact sizes were chosen for this project.

### 4. Split the data

`dataset.py`, thesis 4.3

- Each compound's 20 copies are split into 14 for training, 3 for validation and 3 for testing. A classifier can't name a compound it never saw, so every compound is in all three parts.
- The 352 extra spectra from the database are a separate test. They are not simulated, and nothing is trained on them.
- The open-set test holds out whole compounds to see if a method can find new ones.

### 5. The four methods

`features.py`, `rf.py`, `models.py`, `train.py`, thesis 4.4

These are known algorithms. The building blocks come from libraries, and the NMR parts are written here.

| Method | Settings | From a library | Written here | Idea from |
|---|---|---|---|---|
| Cosine search | no training | NumPy | scoring | library search [7] |
| Random Forest | 500 trees, 145 features | scikit-learn trees | features, compact storage | [8] |
| 1D CNN | 4 conv blocks (32 to 256 filters), 350,988 parameters, up to 25 epochs | PyTorch layers | network layout, training loop | [3], [4] |
| Siamese CNN | same conv blocks, 339,681 parameters, up to 20 epochs | PyTorch layers | pair comparison, choice of pairs | [4], [9] |

Some choices that need a reason:

- The CNN averages over 16 sections of the spectrum, not over all of it. The same peak at 1.2 and 3.7 ppm means different chemistry, so the position has to stay.
- Half of the "different compound" pairs for the Siamese network are look-alikes. Random pairs are often too easy to learn from.
- `augment.py` changes the training spectra a little so the networks don't memorise them. The same is done for Raman [10] and near-infrared spectra [11].
- The Random Forest has its own storage because the scikit-learn version would need about 6 GB of memory for 1,000 compounds.
- The networks use PyTorch because the Siamese network needs its own training loop, which is a normal Python loop there. TensorFlow would work too and wouldn't change the method. For NMR, Hu et al. use PyTorch [12] and pSCNN uses TensorFlow [4].

### 6. Test them

`evaluate.py`, `reliability.py`, `experiments.py`, thesis 4.5 and 4.6

Every method gives each library compound a score, so the same metrics work for all four. Use `--rq` to run a single experiment, for example `python -m nmrid experiment --rq 2`.

| Option | Question |
|---|---|
| `--rq 1` | Which method finds the right compound most often? |
| `--rq 2` | What happens with more noise (up to 10%) or shifted peaks (up to 0.05 ppm)? |
| `--rq 3` | Are hand-made features as good as learned ones? |
| `--rq 4` | How many training spectra are needed (3 to 15 per compound)? |
| `--rq 5` | When can an answer be trusted, and when should the code say "not in the library"? |
| `--rq openset` | Can it find compounds it never trained on? |

- RQ2 only changes the test spectra and doesn't retrain, as Hendrycks and Dietterich do for images [13].
- RQ5 uses conformal prediction: the answer is a list of compounds that contains the right one with a chosen probability [14]. This only holds if the new spectrum resembles the ones used for calibration.

## Compared with pSCNN

Some design ideas come from pSCNN [4], such as comparing two spectra with a CNN. No code was copied. The main differences:

- pSCNN checks whether a compound is in a mixture. This code finds which compound a single spectrum belongs to.
- Its two branches have separate weights. Here they share weights, because both inputs are spectra of single compounds.
- It trains on measured spectra of 24 standards. Here the spectra are built from database peak lists.

## Limitations

- Most test spectra are simulated. The 352 extra spectra are more realistic, but 29 of them were calculated with the program Spartan, not measured.
- The database file has no coupling constants, so peak splitting is not drawn and the field strength setting has no effect in the thesis run.
- Each model was trained once, with seed 0.

### Known issue: atom numbering

The database counts atoms from 0, but `protons_on_atom` in `io_nmrshiftdb.py` counts from 1. A peak therefore gets the proton count of the atom before it. This affects peak heights, not positions.

It was left this way because the thesis results were made with it. With the numbering corrected, top-1 accuracy on the extra spectra goes from 35.8 to 36.1% for the cosine search and from 51.7 to 52.3% for the Random Forest. The two networks were not tested with the correction.

## Other commands

```bash
# identify your own spectrum (Bruker folder or CSV with ppm and intensity)
python -m nmrid search --query spectrum.csv --model cnn --top 10

# change a setting without editing a file
python -m nmrid experiment --rq 1 --set cnn.epochs=30

# redraw the figures without retraining
python -m nmrid replot

# run the tests, about 2 minutes
python -m pytest -q
```

## References

1. Kuhn et al. (2024). Twenty years of nmrshiftdb2. [doi:10.1002/mrc.5418](https://doi.org/10.1002/mrc.5418)
2. Wishart et al. (2022). HMDB 5.0. [doi:10.1093/nar/gkab1062](https://doi.org/10.1093/nar/gkab1062)
3. Huang et al. (2021). Structure elucidation from routine NMR spectra. [doi:10.1039/D1SC04105C](https://doi.org/10.1039/D1SC04105C)
4. Wei et al. (2022). pSCNN, compound identification in mixtures. [doi:10.3390/molecules27123653](https://doi.org/10.3390/molecules27123653), [code](https://github.com/yuxuanliao/pSCNN)
5. Fulmer et al. (2010). NMR chemical shifts of trace impurities. [doi:10.1021/om100106e](https://doi.org/10.1021/om100106e)
6. Dashti et al. (2018). GISSMO, parametrized NMR spin systems. [doi:10.1021/acs.analchem.8b02660](https://doi.org/10.1021/acs.analchem.8b02660)
7. Tulpan et al. (2011). MetaboHunter. [doi:10.1186/1471-2105-12-400](https://doi.org/10.1186/1471-2105-12-400)
8. Breiman (2001). Random forests. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
9. Bromley et al. (1993). Signature verification with a Siamese network. *NIPS* 6.
10. Liu et al. (2017). CNNs for Raman spectrum recognition. [doi:10.1039/C7AN01371J](https://doi.org/10.1039/C7AN01371J)
11. Bjerrum et al. (2017). Data augmentation of spectral data. [arXiv:1710.01927](https://arxiv.org/abs/1710.01927)
12. Hu et al. (2024). Structure elucidation with multitask machine learning. [doi:10.1021/acscentsci.4c01132](https://doi.org/10.1021/acscentsci.4c01132)
13. Hendrycks and Dietterich (2019). Robustness to common corruptions. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
14. Angelopoulos and Bates (2023). Conformal prediction. [doi:10.1561/2200000101](https://doi.org/10.1561/2200000101)

## Licence

MIT, see `LICENSE`. To cite the code, see `CITATION.cff`.
