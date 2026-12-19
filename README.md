# OneNoteToA4

Découpe un PDF canevas OneNote, souvent une page très longue, en feuilles A4 horizontales pour une lecture plus confortable. Pour notre super-prof de Maths & Chimie et mes collègues-élèves de la Prépa 2027 TPTS !

## Utilisation en ligne

L'application web reçoit un PDF, affiche le journal du découpage, puis propose le fichier A4 au téléchargement. Rien n'est conservé après le traitement.

Déploiement prévu sur [Streamlit Community Cloud](https://share.streamlit.io) :

1. Relier ce dépôt GitHub.
2. Fichier d'entrée : `streamlit_app.py`.
3. Dans **Advanced settings**, choisir Python 3.14.

## Utilisation locale

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 -m streamlit run streamlit_app.py
```

Le script console reste disponible :

```powershell
py -3.14 decoupe_canevas_a4.py
```

## Dépendance

PyMuPDF. Cette bibliothèque est sous licence AGPL : le code de cet outil doit rester accessible s'il est proposé en ligne.
