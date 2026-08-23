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


















----> Eteindre les lumiere trop loin ?
----> Herbe très fournie ?
----> heighmap sol

- le gros morceau Nanite — la hiérarchie d'amas avec simplification QEM à frontières verrouillées, pour qu'un même mur ou un même arbre mélange des niveaux différents selon la distance de chaque partie (le v1 « un niveau par instance » est maintenant prouvé sur terrain, murs et arbres — c'est la marche d'après) ;
/// Géométrie 8. Nanite v2 — hiérarchie d'amas QEM à frontières verrouillées, pour qu'un même mur mélange les niveaux selon la distance de chaque partie. Le v1 « un niveau par instance » est prouvé ; c'est LE gros morceau.




1. Translucidité du feuillage — court, et ça soigne le contraste ombre/vert de la forêt.
2. Lampes et émissifs du Bistro (KHR_lights) + décodage des normal maps ddna — pour que le village vive de nuit.
3. étage spatial de ReSTIR



Mipmaps du tableau de textures — le vrai remède au fourmillement au loin ; le fondu de distance actuel est un pansement.
Les traînées des lumières au saut (ta note avec le screenshot) — c'est la réprojection du denoiser DLSS ; à régler via les guides (motion vectors du ciel notamment).
----








9. Résidence partielle des scènes invitées — aujourd'hui le Bistro c'est tout ou rien ; le streamer par morceaux comme les chunks.

Gameplay 10. Collision avec les props et les murs — le perso traverse pylônes, murs et tables ; il faut au minimum des capsules contre les BLAS. 11. L'eau jouable — on a l'eau qui rend bien, mais pas d'interaction (nage, éclaboussures, entrer dedans).

Robustesse / dette 12. Compression GPU des textures (BCn au lieu de PNG décodés) — mémoire ÷4 et chargement du Bistro bien plus court que 40 s. 13. Oracles couvrant arbres et scènes invitées — ce chemin n'est testé par rien aujourd'hui. 14. Comètes — parquées depuis longtemps, à réveiller ou à enterrer.



Brouillard volumétrique


La transparence ![](attachments/1787444996447-image.png)  met du temps a se stabiliser -> pas ouf












