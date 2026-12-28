# WorldBolt

**Un atelier pour expérimenter avec des world models, en commençant par l'imagerie médicale.**

WorldBolt prend un flux d'images à une source, demande à un modèle prédictif ce qu'il attend
ensuite, puis montre et mesure l'écart entre la prédiction et ce qui est arrivé. Sources, modèles
et sorties sont interchangeables : un modèle peut être utilisé, comparé et démontré sur les mêmes
images que n'importe quel autre. L'atelier est écrit en C++23 avec des modules nommés.

[English](../README.md)

> **WorldBolt est un atelier de recherche. Ce n'est pas un dispositif médical** : il n'a aucune
> finalité médicale, et rien de ce qu'il affiche ne doit servir au diagnostic ou au traitement de
> qui que ce soit. Sa documentation réglementaire est un exercice tenu en même temps que le code ;
> elle ne revendique ni conformité ni certification
> ([ADR-009](adr/ADR-009-regulatory-status.md)).

![La page de l'atelier : l'image observée, l'image que le modèle avait prédite, leur différence et l'erreur au cours du temps](images/workshop.png)

<sub>Le fantôme échographique synthétique avec le prédicteur par persistance, 128 x 128 à
30 images par seconde, tel que l'affiche `worldbolt --ui`.</sub>

## Ce qu'il fait aujourd'hui

| | Disponible | Prévu |
|---|---|---|
| **Sources** | Un fantôme échographique synthétique à dynamique connue ; une échographie simulée par un modèle physique, vue d'une sonde qui peut bouger, dans des scènes tirées d'un numéro ([ADR-016](adr/ADR-016-simulated-ultrasound.md)) ; la relecture d'un enregistrement ; un volume NIfTI-1 lu coupe par coupe ([ADR-014](adr/ADR-014-real-images-through-nifti.md)) ; une séquence MetaImage, compressée ou non, lue image par image ([ADR-019](adr/ADR-019-metaimage-sequences.md)) ; des images DICOM monochromes non compressées, image multi-trames ou dossier d'une série ([ADR-015](adr/ADR-015-dicom-images.md)) ; des images PNG en niveaux de gris, une seule ou un dossier ([ADR-023](adr/ADR-023-png-images.md)) ; une caméra, sous Linux, en niveaux de gris ([ADR-024](adr/ADR-024-a-camera-as-a-source.md)) | DICOM compressé ou en couleurs ; un modèle physique plus riche ; de l'anatomie |
| **Modèles** | Deux prédicteurs de référence qui n'apprennent rien : persistance et extrapolation linéaire ; et un filtre ajusté sur la session elle-même, sur toutes ses images ou sur les dernières. Un prédicteur appris, le [prédicteur par patchs](../models/README.md), assemblé à partir de briques du moteur de calcul propre à WorldBolt ([ADR-006](adr/ADR-006-compute-engine.md)), en neuf versions, les cinq dernières informées du mouvement de la sonde, la cinquième choisie pour la façon dont elle guide le bras simulé, la sixième entraînée sur de nombreuses scènes de la source simulée la septième à prédire trois images à l'avance dans son espace latent la huitième sur des images acquises en plus et la neuvième à partir d'un filtre, [aux conditions de leur licence](../models/restricted/README.md) ; un entraîneur propre à l'atelier, sans framework ([ADR-018](adr/ADR-018-training-in-the-workshops-own-code.md)), qui juge aussi un modèle dans la boucle du bras. Un encodeur d'images fait des blocs d'un transformer, qui n'est pas un modèle du monde : assemblé à partir des poids récupérés de DINOv2 small, il donne ce que donne le code de son éditeur pour une image ; de même avec un portage d'USFM, un encodeur d'images échographiques sous une licence qui interdit l'usage commercial. Un encodeur vidéo fait des mêmes blocs, avec un prédicteur qui travaille dans son espace latent, et la même vérification sur V-JEPA 2 ViT-L et une vidéo : notées dans cet espace, ses prédictions ne battent pas la moyenne de ce qu'il a vu ([les exemples](../models/published/README.md)) | D'autres modèles appris ; des backends plus rapides ; un guidage qui anticipe |
| **Sorties** | Mesures (erreur quadratique moyenne, PSNR) ; enregistrements ; une page dans le navigateur ; un bras simulé qui tient la sonde de la source simulée et que les images guident, avec MuJoCo ([ADR-007](adr/ADR-007-robotic-simulation-output.md)) | Le bras dans la page ; plus d'un degré de liberté ; le contact avec le tissu |
| **Moteur de calcul** | L'inventaire de la machine, avec les cartes que montrent le noyau et les pilotes Vulkan, et les liens mesurés sur elle : mémoire, stockage, hôte vers carte et retour (`worldbolt --probe`) ; un tenseur qui connaît son domaine mémoire ; les opérations dont un modèle a besoin, sur un backend scalaire de référence, et sur un backend AVX2 et un backend Vulkan pour les cartes graphiques, chacun comparé à lui ; un backend demi-précision qui garde chaque tenseur en flottants 16 bits, pour mesurer ce que cela coûte à un modèle ; les premières opérations d'un transformer, normalisation des lignes et attention à plusieurs têtes, sur les trois backends, avec l'encodeur d'images pour lequel elles entrent ; un plan d'exécution pour chaque modèle appris, refusé s'il dépasse une mémoire ou s'appuie sur un lien non mesuré, et choisi en mesurant un pas ; les poids lus par une voie, le mapping du fichier ou des lectures directes en parallèle | Plans sur plusieurs exécuteurs, poids lus directement dans la mémoire d'une carte ([ADR-012](adr/ADR-012-placement-by-measurement.md)) |

Les deux prédicteurs de référence sont là à dessein. Les chiffres d'un modèle appris n'ont de sens
qu'à côté de ceux d'un prédicteur qui n'apprend rien, sur les mêmes images ; et l'atelier note un
modèle sur chaque image avant de la lui montrer
([ADR-005](adr/ADR-005-sources-models-sinks-session.md)).

Sur 200 images du fantôme synthétique, avec une graine absente de l'entraînement du modèle appris :

| Prédicteur | Erreur quadratique moyenne | PSNR |
|---|---|---|
| Extrapolation linéaire | 0,0041 | 23,9 dB |
| Persistance | 0,0028 | 25,5 dB |
| Prédicteur par patchs (appris) | 0,0018 | 27,4 dB |

Extrapoler double le bruit d'une image à l'autre, et perd donc contre le fait de ne rien faire. La
première version du modèle appris perdait elle aussi contre la persistance ; c'est la comparaison
qui l'a montré ([ADR-013](adr/ADR-013-weights-as-configuration-items.md)). Ces chiffres portent sur
une mire procédurale et ne disent rien des images médicales.

## Où va le projet

L'objectif principal est une **application en fenêtre native, rendue avec Vulkan**, où l'on
assemble les briques de l'utilisation, de l'entraînement et des applications des world models, et
qui montre ce qui se passe : le processeur, le disque et la carte graphique avec ce qui circule
entre eux, l'inférence et son espace latent, les sorties simulées. Des panneaux translucides se
déplacent au-dessus de la scène ; un panneau qui représente un appareil, une sonde ou un bras, se
détache dans sa propre fenêtre ([ADR-017](adr/ADR-017-native-application.md)). **C'est
commencé.** `worldbolt --view` montre une session dans une fenêtre native : l'image observée, la
prédiction et leur différence, dessinées sur la carte là où elles se trouvent, sous un panneau
translucide, avec une seconde fenêtre pour la source sur demande. Depuis ses panneaux, on met la
session en pause, on avance d'un pas, on la relance, on change de modèle, et l'erreur est tracée au
fil du temps. Une petite vue de la machine flotte au-dessus de la session quand on déplie son
panneau : une image pour la source, le processeur, la mémoire hôte, la carte et la fenêtre, les
liens entre eux, larges comme ce qui y a été mesuré, l'endroit où le modèle est calculé, ce qui
circule, et ce qui prend le temps d'un pas. La source et le bras simulé sont des appareils de l'expérience :
chacun peut être sorti dans sa propre fenêtre puis ramené, la session continuant. La vue du bras
met la vérité de la simulation à côté de ce que le guidage a estimé : où est la cavité et où elle a
été vue, à l'instant et sur les quatre dernières secondes. `worldbolt-native-trial` est l'essai qui a mesuré,
sur la machine de développement, que cette voie tient. La [feuille de route](roadmap.md) donne les épiques qui y mènent, et la page
[jeux de données](datasets.md) recense des données qui pourraient améliorer l'entraînement. Ces
deux documents sont en anglais.

## Compiler

Il vous faut Linux, **GCC 16**, **CMake 4.0 à 4.3**, Ninja et Git. Si les en-têtes Vulkan sont installés, la
sonde interroge aussi les pilotes graphiques ; avec `glslc` en plus, un modèle appris peut être
calculé sur une carte graphique. Sinon l'atelier le dit et calcule sur le processeur. Sous Linux
x86-64, la première configuration télécharge aussi la version épinglée de MuJoCo, 29 Mo, pour le
robot simulé ; `-DWORLDBOLT_MUJOCO=OFF` compile sans. La première configuration
télécharge les dépendances épinglées (SpecLab pour les tests, WebFront pour la page).

```bash
git clone https://github.com/ambroise-leclerc/WorldBolt.git
cd WorldBolt
cmake --preset gcc
cmake --build --preset gcc
ctest --preset gcc
```

[cppmcache](https://github.com/ambroise-leclerc/cppmcache), le cache de compilation pour les
modules C++, est utilisé s'il se trouve dans votre `PATH`
([ADR-003](adr/ADR-003-cppmcache-compiler-cache.md)). Le préréglage `gcc-headless` compile sans la
page et sans WebFront.

## Exécuter

```bash
# Une session sur la source synthétique, résumée dans le terminal
build-gcc/app/worldbolt --frames 120

# La même avec l'autre prédicteur de référence
build-gcc/app/worldbolt --frames 120 --model linear

# Le prédicteur appris : le résumé nomme ses poids, le backend et le temps de prédiction d'un pas
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v3.safetensors
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v3.safetensors --backend reference

# Le même sur une carte graphique : le résumé nomme aussi la carte et son pilote
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --backend vulkan

# Sans --backend, un pas est mesuré sur chaque backend que la machine peut exécuter et le plus rapide est pris.
# --plan affiche le plan entier : ce que chaque mémoire garde et ce qui circule à chaque pas
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --plan

# Ce que contient un fichier de poids ; et les poids publiés par d'autres : chercher sur le Hub
# Hugging Face, télécharger un fichier épinglé et vérifié, lister où sont les modèles de la
# bibliographie (tools/weights/README.md)
build-gcc/app/worldbolt --weights-info models/patch-predictor-v3.safetensors
python3 tools/weights/worldbolt_weights.py search "vjepa2" --safetensors
python3 tools/weights/worldbolt_weights.py catalogue

# Les poids par lectures directes, sans le cache de pages, et ce que mesure chaque façon de lire un fichier
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --lane direct
build-gcc/app/worldbolt --probe-read models/patch-predictor-v1.safetensors

# Une échographie issue d'un modèle physique, la sonde balayant 5 mm de chaque côté en 4 secondes
build-gcc/app/worldbolt --frames 120 --source simulated --probe-sweep 5:4

# Un bras simulé tient la sonde au-dessus d'un tissu qui dérive, guidé par l'image que le modèle prédit.
# Rien de réel n'est déplacé. --guide observed ou --guide none pour comparer ; --model shift pour un
# modèle à qui l'on dit de combien le bras a déplacé la sonde
build-gcc/app/worldbolt --frames 240 --source simulated --robot

# Enregistrer une session, puis rejouer l'enregistrement
build-gcc/app/worldbolt --frames 120 --record session.wbrec
build-gcc/app/worldbolt --source replay --input session.wbrec --frames 0

# Un volume NIfTI, coupe par coupe (données réelles sauf indication contraire ; l'orientation n'est pas appliquée)
build-gcc/app/worldbolt --source nifti --input volume.nii --modality ct --window -160:240 --frames 0

# Des images DICOM : une image multi-trames, ou le dossier d'une série. L'atelier ne fait rien de
# l'identité du patient que portent les fichiers : il vous revient d'établir que vous pouvez les traiter
build-gcc/app/worldbolt --source dicom --input serie/ --window -160:240 --frames 0

# Des images PNG : une seule, ou un dossier, dans l'ordre des noms. Des niveaux de gris seulement :
# une image qui contient une couleur est refusée (ADR-023)
build-gcc/app/worldbolt --source png --input images/ --modality ultrasound --frames 0

# Une caméra reliée à la machine, sous Linux. Elle voit quiconque est devant elle : il vous revient
# d'établir que ces personnes sont d'accord. Rien n'est gardé sans --record. Le panneau
# dit l'âge de ses images (ADR-024)
build-gcc/app/worldbolt --source camera --input /dev/video0 --view

# Un vrai bras de bureau sur un port série : où il dit être, et les déplacements qui le mèneraient
# ailleurs, qui ne sont pas envoyés. Rien ici ne peut le bouger ; soyez tout de même devant (ADR-025)
build-gcc/app/worldbolt --read-arm /dev/ttyACM0 --arm-would-go 0,310,0

# Le même à côté d'une session, dans la fenêtre : une vue à lui, relue quand vous le demandez (ADR-025)
build-gcc/app/worldbolt --view --read-arm /dev/ttyACM0 --arm-would-go 0,310,0

# CECI PEUT DÉPLACER UN VRAI BRAS. Seulement devant lui, son interrupteur à portée de main : c'est l'arrêt
# d'urgence. Le programme qui le déplace se compile avec -DWORLDBOLT_ARM_MOVES=ON. La fenêtre
# s'ouvre sur un écran réservé au bras : lire, vérifier, armer pour une séance, puis un déplacement de 4 mm à
# la fois. Le vrai bras a fait cinq de ces déplacements, trente fois plus lentement qu'aujourd'hui, et a été arrêté pendant deux autres (ADR-025, ADR-026)
build-gcc/app/worldbolt --view --frames 0 --read-arm /dev/ttyACM0 \
    --arm-program build-gcc/mover/worldbolt-arm --arm-record arm-run.txt \
    --arm-camera /dev/video0 --card-side 20 # une caméra qui mesure chaque déplacement, avec deux cartes imprimées (ADR-027) ; ou sans elle

# La même chose sans terminal : ajoute « WorldBolt, real arm » à vos applications, où vous choisissez le bras et la caméra
# par leur nom ; rien n'est ouvert avant « Connect » (--choose-arm, ADR-025)
cmake --build --preset gcc --target worldbolt_menu

# De combien une carte imprimée s'est déplacée, vue par une caméra, à côté d'une carte immobile : imprimez
# docs/bench/measuring-cards.svg, et donnez la distance mesurée sur le papier entre deux disques voisins
# (ADR-027)
build-gcc/app/worldbolt --measure-card /dev/video0 --card-side 20

# La page, dans votre navigateur (Entrée dans le terminal pour arrêter) ; avec des poids, elle
# propose aussi le prédicteur appris
build-gcc/app/worldbolt --ui --weights models/patch-predictor-v1.safetensors
```

```bash
# De quoi la machine est faite, et les liens mesurés sur elle
build-gcc/app/worldbolt --probe

# La même chose, avec le stockage d'un fichier lu directement (le fichier est seulement lu)
build-gcc/app/worldbolt --probe-read chemin/vers/poids.safetensors
```

`worldbolt --help` donne la liste des options. La page est servie sur l'adresse de bouclage de
votre machine, sans authentification : tout programme qui tourne sur la machine peut s'y connecter
pendant qu'elle est servie.

## Organisation

```
src/        la bibliothèque : modules C++23 (core, recording, sources, card, models, sinks, session)
            et les premières parties du moteur de calcul (inventory, links, host, tensor)
app/        l'application : ligne de commande, établi, et la page servie avec WebFront
models/     les poids des modèles appris, avec leur provenance
tools/      le script qui a entraîné les trois premiers, et l'outil pour les poids publiés par d'autres
mover/      worldbolt-arm, qui déplace un bras réel : un programme à part, non compilé par défaut (ADR-026)
tests/      les spécifications, écrites avec SpecLab ; un test CTest par scénario
docs/adr/   les décisions d'architecture (ADR)
docs/bibliography.md   les lectures dont part le projet
software_development_file/   la documentation réglementaire, tenue avec le code
```

- **Les décisions** sont consignées dans [`docs/adr/`](adr/README.md), chacune avec ce qu'elle
  change au dossier réglementaire.
- **Le dossier réglementaire**, dans
  [`software_development_file/`](../software_development_file/README.md), reprend la structure de
  [MduX](https://github.com/Compliatory/MduX) : plan de développement, exigences tracées vers les
  scénarios, architecture, SOUP, gestion des risques, aptitude à l'utilisation, sécurité, et ce
  qu'ajouteront les modèles appris. Un test échoue dès que les exigences et les scénarios cessent
  de se citer mutuellement.
- **La bibliographie**, dans [`docs/bibliography.md`](bibliography.md), recense 48 documents sur
  les world models, la famille JEPA, les modèles de fondation en imagerie médicale, la simulation
  et la fiabilité.

La documentation technique est rédigée en anglais ; cette page en est la seule traduction.

## Contribuer

Voir [CONTRIBUTING.md](../CONTRIBUTING.md). Les contributions sont attribuées aux personnes
physiques qui les écrivent et en répondent.

## Licence

[EUPL-1.2](../LICENSE) ([ADR-001](adr/ADR-001-licence-eupl-1-2.md)), sauf les poids placés sous
[`models/restricted`](../models/restricted/README.md), chacun soumis aux conditions qu'il énonce :
les versions 8 et 9 du prédicteur par patchs ([ADR-022](adr/ADR-022-weights-under-restricted-terms.md)).
Copyright (c) 2026 Ambroise Leclerc et les contributeurs de WorldBolt.
