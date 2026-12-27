# Analyse NLP des critères d'éligibilité d'essais cliniques en ophtalmologie

Projet du cours **Systèmes experts pour la santé**, ESIEE Paris, encadré par Adrien Ugon et Akram Redjdal.

## Objectif

Les essais cliniques décrivent en texte libre qui peut participer (critères d'inclusion) et qui ne le peut pas (critères d'exclusion). Ce projet cherche à exploiter automatiquement ces textes, pour un domaine médical choisi : **l'ophtalmologie**.

## Données

[CHIA](https://huggingface.co/datasets/bigbio/chia) (*Clinical trials with Highly Informative Annotations*) : environ 1 000 essais cliniques issus de clinicaltrials.gov, annotés manuellement (plus de 41 000 entités). Les textes sont en anglais.

Dans CHIA, les critères d'inclusion et d'exclusion d'un essai forment des documents séparés (suffixes `_inc` et `_exc`). Les effectifs ci-dessous comptent des **documents**.

## Démarche et résultats

### 1. Sélection des documents d'ophtalmologie

Recherche de mots-clés après lemmatisation avec spaCy.

| Version | Mots-clés | Documents retenus |
|---|---|---|
| Initiale | ophtalmic, eye, retina, vision, glaucoma, visual | 72 |
| Affinée | ophtalmic, glaucoma, retinal, intraocular, cataract, lenses, lasik, vision, acuity | 45 |

`eye` et `visual` ramenaient trop de faux positifs (par exemple *visual analog scale* pour la douleur).

### 2. Termes saillants (TF-IDF)

TF-IDF sur des n-grammes, avec une liste de mots vides propre au corpus (*study*, *patient*, *history*...).

**Top 10 :** eye, surgery, ocular, glaucoma, visual, corneal, intraocular, pregnant, medication, age.

Le topic modelling fourni dans le sujet met davantage l'accent sur les atteintes liées au diabète (*macular*, *edema*, *diabetic*).

### 3. L'âge comme critère d'éligibilité

Une expression régulière détecte 6 documents mentionnant l'âge comme critère d'inclusion et aucun comme critère d'exclusion. Ce résultat est à prendre avec prudence (voir les limites).

### 4. Reconnaissance d'entités nommées (NER)

- Découpage : 36 documents d'entraînement, 9 de test (aléatoire, `seed=42`)
- Entraînement : 15 époques, taux d'apprentissage 2e-5, batch de 8
- Poids de 10 sur les classes d'entités pour compenser la majorité de tokens `O`

| Modèle | Précision | Rappel | F1 |
|---|---|---|---|
| [`d4data/biomedical-ner-all`](https://huggingface.co/d4data/biomedical-ner-all) | 0,22 | 0,35 | **0,27** |
| [`dmis-lab/biobert-base-cased-v1.1`](https://huggingface.co/dmis-lab/biobert-base-cased-v1.1) | 0,20 | 0,35 | 0,25 |
| [`ShahRishi/OphthaBERT`](https://huggingface.co/ShahRishi/OphthaBERT) | 0,18 | 0,30 | 0,22 |
| [`medspaner/roberta-es-clinical-trials-umls-7sgs-ner`](https://huggingface.co/medspaner/roberta-es-clinical-trials-umls-7sgs-ner) | 0,16 | 0,31 | 0,21 |

Moyennes *micro* sur le jeu de test. Le dernier modèle, nommé « ClinicalBERT » dans le notebook, est un modèle RoBERTa **espagnol**.

La classe `Condition` est la mieux reconnue (F1 entre 0,36 et 0,42). Plusieurs classes (`Drug`, `Device`, `Negation`, `Person`...) ne sont jamais prédites correctement.

## Installation

Python 3.11.

```bash
pip install "datasets<4" "transformers<4.46" torch accelerate spacy nltk scikit-learn pandas seqeval wordcloud matplotlib seaborn jupyter
python -m spacy download en_core_web_sm
```

## Utilisation

```bash
jupyter notebook "projet systeme expert.ipynb"
```

Les modèles et le jeu de données sont téléchargés au premier lancement. L'entraînement sur CPU peut prendre plus d'une heure.

## Limites connues

- **Alignement des annotations :** la position de chaque token est cherchée avec `text.find`, qui renvoie toujours la première occurrence. Les mots répétés peuvent donc être mal étiquetés, ce qui affecte les scores du NER.
- **Critère d'âge :** l'expression régulière d'exclusion est défectueuse. Les suffixes `_inc` / `_exc` des identifiants seraient une source plus fiable.
- **Découpage :** il est aléatoire. La stratification par sous-domaine est préparée mais n'est pas appliquée.
- **Comparaison des modèles :** corpus très petit, et le nombre de tokens évalués varie selon le tokenizer.
- **Exécution de bout en bout :** `X_train` et `X_test` ne sont pas définis, `plotDistributions` est appelée avant sa définition, et les dossiers de sauvegarde (`saved_...`) diffèrent de ceux rechargés pour l'inférence (`saved...`).


## Autrices

Léhna Bouchama & Eve Bensoussan