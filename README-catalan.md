# Paral·lelització d'un entrenador de xarxes neuronals en C: OpenMP, MPI i OpenACC

**[English](README.md)**

Projecte de l'assignatura *Computació d'Altes Prestacions* del grau en Matemàtica Computacional i Analítica de Dades, Universitat Autònoma de Barcelona (2026–2027).

Hem paral·lelitzat tres vegades el mateix programa en C, un perceptró multicapa entrenat per a reconeixement d'imatges: per a CPU multinucli amb **OpenMP**, per a memòria distribuïda amb **MPI** i per a GPU NVIDIA amb **OpenACC**. Totes les execucions s'han llançat al clúster de la universitat amb SLURM.

> **Sobre el codi.** El programa base el proporcionava l'assignatura i, a petició del professorat, el codi font no es publica. Aquest repositori documenta l'enfocament, les decisions i els resultats. Si us interessa, us podem ensenyar la implementació.

## Resultats principals

| Part | Plataforma | Millor temps | Temps seqüencial | Speedup |
|---|---|---|---|---|
| OpenMP | 12 fils de CPU | 5,72 s | 40,74 s | **7,1×** |
| MPI | 6 processos | 3,80 s | 12,10 s | **3,2×** |
| OpenACC | NVIDIA RTX 5070 | 1,06 s | 6,53 s | **6,2×** |

Cada speedup es mesura respecte al temps seqüencial al mateix maquinari, de manera que les files no són comparables entre si. La precisió al test es manté al voltant del 98 % (≈ 929 / 946 imatges) a totes les versions.

## El programa

- Xarxa totalment connectada amb 1024 → 500 → 300 → 135 → 10 neurones: ReLU a les capes ocultes, sigmoide a la sortida i entropia creuada binària com a funció de pèrdua.
- Descens del gradient per mini-batches de 50 imatges, 10 èpoques, 1.934 imatges d'entrenament i 946 de test.
- Sis funcions d'entrenament: `feed_input`, `init_deltas`, `forward_prop`, `compute_loss`, `back_prop` i `update_weights`.

La nostra feina ha estat decidir on i com paral·lelitzar, mesurar cada decisió i reestructurar el codi allà on l'estructura original impedia el paral·lelisme.

## Metodologia

- Cada configuració s'ha executat diverses vegades (10 durant l'ajust, 20 per a les comparacions finals). Les taules mostren mitjana ± desviació estàndard.
- Speedup $S_p = T_1 / T_p$ i eficiència $E_p = S_p / p$.
- Els resultats finals es comparen amb temps de referència donats per l'assignatura.
- Eines: GCC, Open MPI, NVIDIA HPC SDK (`nvc`), SLURM, Nsight Systems (`nsys`), `perf`, Git i Python per recollir i resumir les execucions.


---

## Part 1: OpenMP (memòria compartida)

### Enfocament

Paral·lelisme a nivell de bucle, funció per funció. Primer cada funció s'ha paral·lelitzat i cronometrat per separat, amb la resta en seqüencial. Després s'han anat afegint una a una sobre les dues que clarament milloraven el temps.

### Observacions clau

- **Els bucles petits, per si sols, van més lents en paral·lel.** `feed_input` copia 1.024 valors per imatge, i `init_deltas`, `compute_loss` i `update_weights` fan una feina igual de lleugera. Paral·lelitzades per separat, cadascuna feia el programa més lent o no el canviava, perquè crear i sincronitzar fils costava més que la feina mateixa. Un cop `forward_prop` i `back_prop` ja eren paral·leles, afegir-les sí que ajudava (vegeu la taula de sota).
- **Un acumulador local ha guanyat al paral·lelisme.** A `forward_prop`, acumular la suma ponderada de cada neurona en una variable local en lloc d'escriure a un vector compartit a cada iteració va baixar el temps *seqüencial* de 40,7 s a 28,9 s, i el nombre d'instruccions d'uns 203 G a 135 G (mesurat amb `perf`). Després el bucle interior es va vectoritzar amb una reducció `omp simd`.
- **Condicions de carrera a `back_prop`.** La primera versió perdia precisió. Els bucles d'una regió paral·lela sense directiva de repartiment els executen *tots* els fils, així que els gradients s'acumulaven diverses vegades. Executar-los amb un sol fil ho corregia, però aquella part quedava en seqüencial. Les actualitzacions atòmiques eren massa lentes (133.350 operacions atòmiques per crida). La versió final fa servir una reducció sobre el vector de l'error propagat, que va baixar `back_prop` sola de 26,9 s a 10,1 s amb 10 fils.
- **La planificació estàtica és la millor.** Totes les iteracions tenen un cost pràcticament igual, així que les planificacions dinàmica i guiada només afegeixen sobrecàrrega: eren un 4–11 % més lentes a `forward_prop` i un 28–99 % més lentes a `back_prop`.

### Construcció de la versió final (8 fils, 10 execucions cadascuna)

| Funcions paral·lelitzades | Temps (s) |
|---|---|
| `forward_prop` + `back_prop` | 8,37 ± 0,09 |
| + `feed_input` | 7,19 ± 0,04 |
| + `init_deltas` | 6,97 ± 0,14 |
| + `compute_loss` | 6,91 ± 0,04 |
| + `update_weights` | 6,42 ± 0,04 |

`compute_loss` gairebé no canviava el temps mitjà. L'hem mantinguda perquè les execucions tenien menys variància.

### Resultats finals (20 execucions cadascuna)

| Fils | Temps (s) | Speedup | Eficiència | Referència de l'assignatura (s) |
|---|---|---|---|---|
| 2 | 20,41 ± 0,04 | 2,00 | 1,00 | 22,54 |
| 4 | 10,71 ± 0,04 | 3,80 | 0,95 | 11,73 |
| 6 | 7,75 ± 0,03 | 5,26 | 0,88 | 8,31 |
| 12 | 5,72 ± 0,14 | 7,12 | 0,59 | 5,26 |

El speedup es calcula respecte al temps seqüencial de referència (40,74 s). Amb 2, 4 i 6 fils, les 20 execucions van ser més ràpides que la referència. Amb 12 fils vam quedar un 8,7 % per sobre.

![Speedup i eficiència d'OpenMP](figures/openmp_scaling_ca.png)

---

## Part 2: MPI (memòria distribuïda)

### Enfocament

Les èpoques i els batches no es poden executar en paral·lel: cada batch comença amb els pesos actualitzats per l'anterior. En canvi, hem repartit les imatges **dins de cada batch**.

- El procés *r* processa les imatges *r*, *r + P*, *r + 2P*, … del batch i acumula els seus propis gradients.
- En acabar el batch, un `MPI_Allreduce` in-place per capa suma els gradients dels pesos i un altre els dels biaixos. Tots els processos reben el gradient global i apliquen la mateixa actualització, de manera que totes les còpies de la xarxa es mantenen idèntiques.
- La pèrdua es combina amb `MPI_Reduce` una vegada per època, només per mostrar-la.

La primera versió feia servir `MPI_Reduce` seguit de `MPI_Bcast`. Unir-los en un `MPI_Allreduce` va reduir a la meitat les crides col·lectives per capa (de 4 a 2).

### Resultats (20 execucions cadascuna)

| Partició | Processos | Temps (s) | Speedup | Eficiència | Referència de l'assignatura (s) |
|---|---|---|---|---|---|
| `nodo.q` | 2 | 30,77 ± 1,22 | 1,32 | 0,66 | 29,47 |
| `nodo.q` | 4 | 18,91 ± 0,70 | 2,15 | 0,54 | 18,38 |
| `nodo.q` | 6 | 18,80 ± 0,49 | 2,17 | 0,36 | 17,82 |
| `new-nodo.q` | 2 | 6,58 ± 0,10 | 1,84 | 0,92 | 6,93 |
| `new-nodo.q` | 4 | 4,12 ± 0,09 | 2,94 | 0,73 | 3,90 |
| `new-nodo.q` | 6 | 3,80 ± 0,20 | 3,18 | 0,53 | 3,58 |

Els speedups fan servir el temps seqüencial de referència de cada partició (40,74 s i 12,10 s). Vam quedar entre un 2,9 i un 6,3 % per sobre dels temps de referència, i per sota amb 2 processos a `new-nodo.q`.

### Per què escala menys

Cada batch de 50 imatges acaba amb un all-reduce d'uns 704.000 gradients de pesos (≈ 2,8 MB). Amb 6 processos, cadascun només processa 8 o 9 imatges per batch, i la comunicació pesa cada vegada més. A `nodo.q`, passar de 4 a 6 processos gairebé no canvia el temps (de 18,9 s a 18,8 s).

![Speedup d'MPI](figures/mpi_speedup_ca.png)

---

## Part 3: OpenACC (GPU)

### Enfocament

- **Les dades es queden a la GPU.** Tot es puja una sola vegada al principi i s'allibera al final. Durant l'entrenament només es baixen la pèrdua (una vegada per època) i les prediccions finals. Per fer-ho, les imatges i les sortides esperades van passar de vectors de punters a vectors contigus.
- **Cua asíncrona.** Tots els kernels s'encuen de manera asíncrona a la mateixa cua, així que es respecten les dependències sense bloquejar. La CPU només espera abans de llegir resultats.
- **`back_prop` reestructurada** en tres passos independents (error i gradients dels biaixos, gradients dels pesos i error de la capa anterior). L'error de la capa anterior s'acumulava des del bucle exterior, cosa que a la GPU provoca condicions de carrera. L'hem reformulat perquè cada fil calculi una suma sencera, cosa que elimina del tot les operacions atòmiques i manté el mateix ordre de suma.
- **La pèrdua es calcula a la GPU, dins de `back_prop`**, en lloc que `compute_loss` retorni un valor a la CPU per cada imatge.

### Resultats (10 execucions cadascuna, sense perfilador)

| Versió | Temps (s) | Speedup |
|---|---|---|
| Seqüencial | 6,53 | 1,00 |
| Primera versió a GPU (RTX 5070) | 3,18 | 2,05 |
| Optimitzada (RTX 3080) | 1,34 ± 0,03 | 4,87 |
| Optimitzada (RTX 5070) | 1,06 ± 0,01 | **6,17** |

La base seqüencial és el nostre propi codi seqüencial optimitzat, no el programa original.

### Què va mostrar el perfilat (Nsight Systems, RTX 5070)

La primera versió a GPU feia 19.000 còpies GPU→CPU. Això són 38 batches × 50 imatges × 10 èpoques: exactament una còpia per imatge d'entrenament, causada per `compute_loss` retornant el resultat a la CPU. Cada còpia obligava, a més, a sincronitzar, i això bloquejava la cua asíncrona.

| Mètrica | Primera versió | Optimitzada | Canvi |
|---|---|---|---|
| Sincronitzacions CPU–GPU | 701.453 | 42 | −99,99 % |
| Llançaments de kernels | 350.716 | 312.726 | −10,8 % |
| Còpies GPU→CPU | 19.001 | 11 | −99,94 % |
| Volum GPU→CPU | 0,190 MB | 0,039 MB | −79 % |
| Temps a l'API de CUDA | 2.688 ms | 1.024 ms | −61,9 % |

Tots els recomptes coincideixen amb el que vam calcular a mà abans de perfilar, incloses les 11 còpies que queden (10 de la pèrdua i 1 de les prediccions). A la versió optimitzada, gairebé tot el temps d'API restant (997 de 1.024 ms) és llançament de kernels, així que el següent pas seria fusionar els kernels petits.

![Perfilat d'OpenACC](figures/openacc_profiling_ca.png)

### Dues sorpreses

- **Pèrdua baixa, precisió dolenta.** En una versió intermèdia on només s'havia passat la gestió de dades a la GPU, la pèrdua baixava fins a 0,010, però la precisió al test queia a 146 / 946. L'entrenament encara es feia a la CPU mentre la GPU conservava els pesos inicials, i en copiar-los de tornada al final sobreescrivien els entrenats.
- **El perfilador canvia la classificació.** Amb `nsys`, la RTX 3080 semblava un 4 % més ràpida que la RTX 5070. Sense el perfilador, la RTX 5070 és un 21 % més ràpida. La sobrecàrrega del perfilador era diferent a cada node, així que comparem les GPU només amb execucions sense perfilar.

---

## Què hem après

- **Sobrecàrrega contra feina.** Paral·lelitzar només surt a compte quan cada fil té prou feina. Els bucles petits, per si sols, alenteixen el programa.
- **L'accés a memòria importa tant com el nombre de fils.** Canviar com s'acumulava una sola suma va accelerar el codi seqüencial més que diverses de les nostres paral·lelitzacions.
- **La granularitat de la sincronització marca el límit.** Un all-reduce per batch a MPI i un viatge CPU–GPU per imatge a OpenACC eren els principals colls d'ampolla.
- **Perfilar i comprovar amb aritmètica.** Predir quantes còpies i llançaments hi hauria d'haver ens va permetre trobar exactament la causa de cada coll d'ampolla.
- **Primer, la correcció.** Una versió més ràpida que perd precisió no és una millora.

## Autors

Miguel Arlindo Correia Salgueiro i Oriol Figueras Ollé.