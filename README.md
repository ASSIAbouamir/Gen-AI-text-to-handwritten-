# Text to handwriting

A Streamlit application that turns typed English text into an image of handwriting. It uses the pretrained **Handwriting Transformers** model.

![The words hello world written by the model](docs/sample.png)

> **This is not my model.** The model, its training code and its weights come from [Handwriting Transformers](https://github.com/ankanbhunia/Handwriting-Transformers) by Bhunia et al. (ICCV 2021). My part is the web application and the test scripts. See [AUTHORS.md](AUTHORS.md).

## How it works

1. The text is split into words and encoded character by character.
2. The application picks one writer at random from the sample file, with 15 example word images.
3. A Transformer reads the examples to learn the writing style, then combines that style with the text.
4. A generator produces the image, which can be downloaded as a PNG.

## Run it

You need Python 3.9 or later. A GPU helps but is not required.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ASSIAbouamir/Gen-AI-text-to-handwritten-.git
cd Gen-AI-text-to-handwritten-
pip install -r requirements.txt

# Pretrained weights and samples, shared by the original authors
gdown 16g9zgysQnWk7-353_tMig92KsZsrcM6k
unzip files.zip && rm files.zip

streamlit run streamlit_app.py
```

On Windows, run `git clone` without `GIT_LFS_SKIP_SMUDGE=1`, or set that variable first.

## Files

| Path | Content |
|---|---|
| `streamlit_app.py` | Web application |
| `test_*.py`, `check_alphabet.py`, `inspect_checkpoint.py` | Scripts that check the alphabet, the weights and the output. They need the downloaded files. |
| `demo.ipynb`, `demo_custom_handwriting.ipynb` | Notebooks |
| `models/`, `data/`, `util/`, `train.py`, `params.py` | Model and training code |
| `INSTALL.md` | Original installation and training notes |

## Paper

[docs/paper.pdf](docs/paper.pdf) compares several ways to generate handwriting. This repository covers only the Handwriting Transformers part. It does not contain the other models, the participant study or the evaluation scripts described in the paper.

## Limits

- Only the 80 characters in `params.py` are supported, so accented letters do not work.
- The writing style is chosen at random.

## License

The original repository does not state a license, so this one does not grant one either. Contact the original authors before reusing the model or its code.

## Citation

```bibtex
@InProceedings{Bhunia_2021_ICCV,
  author    = {Bhunia, Ankan Kumar and Khan, Salman and Cholakkal, Hisham and Anwer, Rao Muhammad and Khan, Fahad Shahbaz and Shah, Mubarak},
  title     = {Handwriting Transformers},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021},
  pages     = {1086-1094}
}
```
