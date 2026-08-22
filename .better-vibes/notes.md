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






1. Translucidité du feuillage — court, et ça soigne le contraste ombre/vert de la forêt.
2. Lampes et émissifs du Bistro (KHR_lights) + décodage des normal maps ddna — pour que le village vive de nuit.


----



Les lampes du Bistro n'existent pas chez nous — l'intérieur de cette scène est conçu pour être éclairé par ses appliques et ses lustres (KHR_lights + matériaux émissifs), qu'on ne charge pas encore. Dans le rendu de référence d'Amazon, la salle est chaleureuse parce qu'elle est éclairée artificiellement, même de jour.
Le rebond indirect est faible en intérieur — la lumière qui devrait entrer par la porte, frapper le sol et se diffuser dans la pièce, c'est exactement ce que l'étage spatial de ReSTIR améliorera. Là, seule la tache directe près de la porte vit.





Mipmaps du tableau de textures — le vrai remède au fourmillement au loin ; le fondu de distance actuel est un pansement.
ReSTIR étage spatial — les papiers repérés décrivent exactement nos symptômes ; c'est ce qui fera passer les intérieurs et la nuit.
Les traînées des lumières au saut (ta note avec le screenshot) — c'est la réprojection du denoiser DLSS ; à régler via les guides (motion vectors du ciel notamment).

Test de la chambre noire (ta note) — pièce fermée, soleil dehors, zéro fuite : un excellent oracle de qualité.
Neige par sommet — retirée à cause des carrés, à remettre proprement.
Géométrie 8. Nanite v2 — hiérarchie d'amas QEM à frontières verrouillées, pour qu'un même mur mélange les niveaux selon la distance de chaque partie. Le v1 « un niveau par instance » est prouvé ; c'est LE gros morceau. 9. Résidence partielle des scènes invitées — aujourd'hui le Bistro c'est tout ou rien ; le streamer par morceaux comme les chunks.

Gameplay 10. Collision avec les props et les murs — le perso traverse pylônes, murs et tables ; il faut au minimum des capsules contre les BLAS. 11. L'eau jouable — on a l'eau qui rend bien, mais pas d'interaction (nage, éclaboussures, entrer dedans).

Robustesse / dette 12. Compression GPU des textures (BCn au lieu de PNG décodés) — mémoire ÷4 et chargement du Bistro bien plus court que 40 s. 13. Oracles couvrant arbres et scènes invitées — ce chemin n'est testé par rien aujourd'hui. 14. Comètes — parquées depuis longtemps, à réveiller ou à enterrer.


















