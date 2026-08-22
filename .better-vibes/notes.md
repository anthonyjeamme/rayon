Terminer des tests (tout noir , plein de lumières ?, nombre de triangle élevés)

-> grouping de triangles
-> test de la chambre noir, dehors soleil -> pas de fuite de lumiere dans la pièce
-> De l'eau !

Passer aux systemes openworld ?

tester de l'eau


Questions

- On peut configurer la durée des "trainées" ?


quand on saute, les lumieres font des trainés, surtout sur le skybox
![](attachments/1787315597922-image.png) 





















Pour la suite, mon ordre : 1) la translucidité du feuillage (court, et ça soigne ton contraste) ; 2) le gros morceau Nanite — la hiérarchie d'amas avec simplification QEM à frontières verrouillées, pour qu'un même mur ou un même arbre mélange des niveaux différents selon la distance de chaque partie (le v1 « un niveau par instance » est maintenant prouvé sur terrain, murs et arbres — c'est la marche d'après) ; 3) en fond de tiroir : les comètes (parquées), et la collision avec les props (le perso traverse toujours pylônes et murs).





























