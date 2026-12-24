# Projet de Physique Numérique : GW150914

## Résumé du projet
L'événement **GW150914** est une détection d'ondes gravitationnelles le 14 septembre 2015, venant de la coalescence de 2 trous noirs. L'objectif de ce projet est d'estimer des paramètres de cet événement (masses et spins selon *z* des deux trous noirs, angle d'inclinaison du plan orbital par rapport à la ligne de visée, phase orbitale au moment de la coalescence, amplitude du signal, déphasage global, et décalage temporel pour faire coïncider le modèle aux données) en utilisant l'algorithme Metropolis-Hastings.

## Structure des fichiers
### 1. `mainMH.py`
Le premier fichier Python est centré sur l'étude de l'algorithme MCMC Metropolis-Hastings, en implémentant, testant et comparant plusieurs variantes. La structure est la suivante :
- Avec une distribution cible connue, dans un premier temps une gaussienne, on regarde l'influence de certains paramètres (écart-type de la distribution cible $\sigma_f$ et écart-type de proposition d'un nouveau point $\sigma_0$).
- Avec une gaussienne double, on regarde l'influence du paramètre écart-type de proposition d'un nouveau point $\sigma_0$ en utilisant 1 unique $\sigma_0$ et un explorateur.
- Avec une gaussienne double, on regarde encore l'influence du paramètre écart-type de proposition d'un nouveau point $\sigma_0$ en utilisant 1 liste de $\sigma_0$ (un $\sigma_0$ est choisi aléatoirement à chaque proposition de nouveau point), et un explorateur.
- Enfin, on regarde l'influence de l'utilisation de plusieurs explorateurs.

### 2. `maindon.py`
Le second fichier Python est centré sur la visualisation et l'étude des données réelles. Sa structure est la suivante :
- On importe les données, on les prépare pour la visualisation (blanchissement, et utilisation de filtre passe-bande), puis on les visualise.
- On s'intéresse à la génération d'une onde à partir de paramètres (que l'on cherchera à estimer plus tard).
- Enfin, la dernière partie est réservée à l'implémentation et l'utilisation du MCMC, avec lequel on essayera d'estimer les paramètres de l'événement.

### 3. Fichiers de données `.hdf5`
Les deux derniers fichiers `H-H1_LOSC_4_V1-1126256640-4096.hdf5` et `L-L1_LOSC_4_V1-1126256640-4096.hdf5` sont les données réelles, qui doivent être mises dans le même dossier que `maindon.py` pour que ce dernier puisse être exécuté.

## Instructions pour faire tourner le code
Les deux fichiers Python sont à exécuter avec l'environnement à créer avec les commandes ci-dessous :

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib h5py scipy gwpy pycbc tqdm
```

Pour lancer les scripts, il suffit de lancer les commandes suivantes dans le terminal :

```bash
python3 mainMH.py
```
Ce script affiche 3 figures et les temps d'exécution dans le terminal.

```bash
python3 maindon.py
```
Ce script affiche 9 figures et les paramètres estimés à la fin (l'exécution prend quelques minutes).
