Terminer des tests (tout noir , plein de lumières ?, nombre de triangle élevés)

Passer aux systemes openworld ?

tester de l'eau




----
Ce que je retiens, dans l'ordre où je le ferais :

1. Le BRDF — GGX et la conservation d'énergie. C'est le seul point de la liste qui soit un socle : un cache de lumière ou un ReSTIR posés sur un BRDF faux accélèrent la production d'images fausses. Notre lobe spéculaire est un bricolage (reflect + roughness² × direction aléatoire), sans terme de masquage-ombrage ni pdf correcte — donc l'énergie du spéculaire n'est juste par accident. Et c'est le meilleur rapport effort/résultat : on a déjà le four blanc pour le prouver chiffres en main, et l'image change visiblement.

2. L'échantillonnage de lumières. C'est là que ta note « plein de lumières ? » tombe juste. Aujourd'hui la NEE tire une lumière au hasard uniformément (pdf = 1/(aire × n)) : avec deux sources ça marche, avec deux cents le bruit explose parce qu'on passe notre temps à échantillonner des lampes qui n'éclairent pas le point. Un échantillonnage par importance puis, plus tard, ReSTIR. C'est le vrai front de recherche, et c'est aussi le plus gros morceau.

3. Le cache de lumière en dernier des trois. C'est une optimisation, pas une correction. Elle prend tout son sens quand la qualité est déjà bonne.

Sur l'openworld : pas maintenant, et j'ai une raison concrète et fraîche. On vient de buter sur la limite de 128 Mo du buffer de triangles — non pas à cause de la voie matérielle, mais parce que le buffer est dimensionné sur la scène cuite que les oracles logiciels exigent, chaque instance dupliquée. Notre architecture de scène plafonne donc déjà sur une pièce avec douze personnages. Découpler la géométrie de test de la géométrie de rendu est le prérequis, et c'est du travail utile qui ne se voit pas à l'écran.

Et tes trois tests, je les prendrais avant tout ça — ils sont rapides et ils gardent nos arrières. « Tout noir » surtout : une scène sans aucune source doit rendre un noir exact, et c'est le pendant du four blanc (l'un attrape l'énergie perdue, l'autre l'énergie inventée). Vu le nombre de fois où je me suis fait avoir aujourd'hui par une vérification qui ne vérifiait pas ce que je croyais, ça vaut le détour.

![](attachments/1787231437307-image.png) 