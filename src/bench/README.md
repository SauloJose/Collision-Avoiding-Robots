# Métodos do benchmark: capacidades e limitações atuais

Este documento descreve os métodos registrados no runner geral
(`src/bench/controllers.py`) e o HPSTN, que possui uma integração independente,
além de explicar como funcionam com o IR-Sim. As limitações abaixo são da
implementação e dos adaptadores deste repositório; não descrevem
necessariamente todas as capacidades das formulações originais.

## Resumo

| Método | Cinemática aceita pelo runner | Representação de obstáculos | Sensores / DRL | Limites e restrições principais |
|---|---|---|---|---|
| `orca` | Apenas omnidirecional | Círculos e segmentos de polígonos; a integração trata os obstáculos do cenário como estáticos. Robôs são círculos. | Estado completo do simulador; sem sensores e sem DRL. | Velocidade máxima compartilhada pela equipe e aceleração do planejador; o simulador ainda limita cada comando individualmente. |
| `rvo` | Apenas omnidirecional | Obstáculos circulares; segmentos de polígonos não são usados pelo `PyRVO`. A integração trata os obstáculos do cenário como estáticos. | Estado completo do simulador; sem sensores e sem DRL. | Velocidade e aceleração limitadas pelo planejador; amostragem de velocidades e resolução de vizinhança finitas. |
| `sorca` | Apenas diferencial | Mesmo suporte de círculos e segmentos do ORCA; obstáculos do cenário tratados como estáticos. Robôs modelados por discos efetivos. | Estado completo do simulador; sem sensores e sem DRL. | Limite de velocidade e aceleração no planejador, saturação das velocidades das rodas e limites finais do simulador. |
| `nhorca` | Apenas diferencial | Mesmo suporte de círculos e segmentos do ORCA; obstáculos do cenário tratados como estáticos. Robôs modelados por discos expandidos. | Estado completo do simulador; sem sensores e sem DRL. | Limites cinemáticos aproximados pelo conjunto de velocidades alcançáveis; saturação das rodas e limites finais do simulador. |
| `vo` | Apenas omnidirecional | Todos os obstáculos são aproximados por círculos; usa a velocidade atual para obstáculos móveis. | Estado completo do simulador; sem sensores e sem DRL. | Velocidade máxima compartilhada, aceleração configurada no controlador e busca amostrada em um horizonte e alcance limitados. |
| `dwa` | Equipe exclusivamente diferencial | Círculos e polígonos pela geometria real; robôs vizinhos são obstáculos móveis. | Estado completo do simulador; sem sensores e sem DRL. | Usa limites individuais de velocidade e uma janela de aceleração definida no DWA; não aceita cenários com robôs holonômicos. |
| `rlrvo` | Diferencial e omnidirecional | Obstáculos circulares derivados da observação; considera velocidade atual e vizinhos próximos. | Política recorrente pré-treinada (DRL); observação derivada do estado do simulador, não de lidar. | Política usa `v_max=1.0 m/s` por padrão; comandos são limitados pelo espaço de ação do cenário. Não há limite explícito de aceleração. |
| `hpstn` | Apenas diferencial, robôs circulares | Lidar 2D para obstáculos; estado do simulador para vizinhos, com limites definidos pelo checkpoint. | Política recorrente pré-treinada (DRL), histórico de três quadros e lidar simulado. | Registrado no runner geral; usa limite de ação do checkpoint e saturação pelas velocidades máximas do robô. |

Os controladores clássicos consultam diretamente os estados e objetos do IR-Sim,
sem dados de sensores. O `rlrvo` também recebe uma observação construída a partir
dos estados do simulador, sem lidar. O HPSTN usa lidar 2D simulado para
obstáculos, mas obtém as informações de vizinhos diretamente do estado do
IR-Sim; assim, sua observação é parcialmente baseada em sensor e parcialmente
privilegiada.

## Detalhes por método

### ORCA (`orca`)

- O adaptador aceita apenas equipes omnidirecionais e fornece posição,
  velocidade, meta e raio dos robôs ao planejador.
- Robôs são tratados como discos. Obstáculos circulares são tratados como
  círculos; obstáculos poligonais estáticos podem ser fornecidos como segmentos
  de borda.
- Na integração atual, `IRSimAdapter` monta a lista de obstáculos estáticos a
  partir de `sim.obstacle_list` sem encaminhar suas velocidades. Assim, um
  obstáculo móvel presente nessa lista não é previsto como móvel pelo ORCA.
- O planejador usa horizonte de colisão e alcance de vizinhança finitos
  (`t_h=1.5 s`, `d_max=6 m`) e considera no máximo 10 vizinhos.
- O limite de velocidade é um único valor para a equipe, calculado a partir do
  maior limite entre os robôs. O planejador limita a variação de velocidade
  usando `a_max=20.5`; esse valor não é lido como limite de aceleração
  individual de cada robô.

### RVO (`rvo`)

- O adaptador aceita apenas equipes omnidirecionais.
- O `PyRVO` recebe obstáculos circulares. Embora a interface aceite
  `static_lines`, a implementação atual os ignora; por isso, bordas poligonais
  fornecidas pelo adaptador não protegem o robô neste método.
- Assim como no ORCA, os obstáculos da lista do simulador chegam ao adaptador
  como estáticos, sem previsão de velocidade para objetos móveis.
- Os robôs são processados sequencialmente por prioridade de proximidade da
  meta. Os robôs já processados tornam-se restrições não recíprocas para os
  seguintes; isso pode tornar o resultado dependente dessa ordem.
- A busca de velocidade é amostrada (`30 x 30` amostras por padrão), com
  horizonte de `5 s` e alcance de `10 m`. Esses valores limitam a resolução e a
  distância consideradas.
- No benchmark, a velocidade máxima é compartilhada pela equipe e
  `a_max=20.5` é usado para formar a janela dinâmica. O simulador limita cada
  comando conforme o espaço de ação do respectivo robô.

### S-ORCA (`sorca`)

- O adaptador aceita apenas equipes diferenciais.
- Aplica ORCA em um centro efetivo deslocado e converte a velocidade holonômica
  calculada em velocidades das rodas. Essa representação aproxima os robôs por
  discos, com raio efetivo expandido; não representa exatamente corpos
  retangulares.
- Usa o suporte de obstáculos circulares e segmentos de borda herdado do ORCA.
  Porém, a integração também trata os objetos de `sim.obstacle_list` como
  estáticos, sem usar a velocidade de obstáculos móveis.
- O limite de velocidade e `a_max=20.5` são compartilhados na configuração do
  planejador. As velocidades das rodas são saturadas; não há, no adaptador,
  limite angular individual separado além dos limites finais impostos pelo
  simulador.

### NH-ORCA (`nhorca`)

- O adaptador aceita apenas equipes diferenciais.
- Calcula ORCA para discos com raio expandido e projeta os comandos na região
  de velocidades alcançáveis pelo robô diferencial. O erro de acompanhamento é
  modelado, mas o corpo continua sendo aproximado por um disco, não por sua
  geometria exata.
- Suporta obstáculos circulares e segmentos de borda por meio do núcleo ORCA;
  na integração atual, os objetos de `sim.obstacle_list` são tratados como
  estáticos.
- No benchmark, `v_max` e `a_max=20.5` são compartilhados pela equipe. O limite
  angular interno padrão é `w_max=2*v_max`, não um valor específico obtido de
  cada robô. As velocidades das rodas e, depois, os comandos são limitados pelo
  simulador.

### VO (`vo`)

- O adaptador aceita apenas equipes omnidirecionais.
- Robôs e obstáculos são representados por círculos. Para obstáculos
  poligonais, o adaptador usa centro e raio aproximados; não fornece segmentos
  de parede ao VO.
- Ao contrário do adaptador ORCA, o `VOController` lê a velocidade atual dos
  objetos em `sim.obstacle_list`. A previsão supõe que essa velocidade permaneça
  constante durante o horizonte; não modela mudanças futuras de trajetória.
- O método usa `t_h=5 s`, `d_max=10 m` e uma busca amostrada de `30 x 30`
  velocidades. No benchmark, `a_max=2.0` é o padrão, e a velocidade máxima é
  compartilhada pela equipe. Limites individuais finais continuam a cargo do
  simulador.

### DWA (`dwa`)

- O adaptador processa cada robô diferencial da equipe; os outros robôs são
  considerados obstáculos móveis circulares, com velocidade atual constante.
  Cenários com robôs holonômicos não são compatíveis com o método.
- Obstáculos circulares usam centro e raio do IR-Sim; polígonos são verificados
  pela distância às arestas reais, evitando falsos bloqueios causados pelo
  círculo que os envolve. Obstáculos móveis têm movimento previsto com
  velocidade atual constante.
- O benchmark usa por padrão `NH_env2` a `NH_env5`, cenários com equipes
  diferenciais; `env1` e `env6` misturam cinemáticas e não são compatíveis.
- DWA é um planejador local, sem busca global de rotas nem coordenação explícita
  de prioridades entre robôs. Em cruzamentos congestionados pode haver deadlock
  mesmo sem colisão; uma execução sem erros não garante sucesso em todos os
  mapas.
- A busca prevê trajetórias por `3 s`, considera obstáculos em até `5 m` e
  amostra velocidades linear e angular em passos de `0.02`.
- Os limites de velocidade linear e angular são atualizados a partir dos
  limites do robô no IR-Sim. A janela de aceleração usa os padrões internos do
  DWA (`1 m/s²` linear e `100 graus/s²` angular); esses valores não são
  automaticamente inferidos dos limites de aceleração do YAML.
- Não usa lidar: consulta diretamente o estado do robô e a lista de obstáculos
  do simulador.

### RL-RVO (`rlrvo`)

- É o único método registrado que usa DRL: uma política recorrente
  pré-treinada. O benchmark carrega o checkpoint padrão do projeto ou o
  checkpoint informado pelo usuário; não treina a política durante a execução
  do benchmark.
- Aceita robôs diferenciais e omnidirecionais, mas não outras cinemáticas.
  Para robôs diferenciais, converte a velocidade prevista pela política em
  velocidade linear e angular.
- A política considera no máximo cinco vizinhos dentro de `4 m`. A observação
  inclui estado próprio, velocidade desejada e características relativas de
  vizinhos/obstáculos; entidades geométricas são representadas por círculos.
  Polígonos, portanto, não são tratados pela geometria exata.
- A observação de obstáculos inclui posição, velocidade e raio obtidos do
  `IRSimGymEnv`. Não é uma observação de lidar nem uma percepção com alcance
  limitado por sensor; a seleção de vizinhos é uma limitação do modelo.
- A configuração padrão da política usa `v_max=1.0 m/s`. O incremento previsto
  pela rede é limitado, mas não há uma restrição explícita de aceleração por
  segundo. O benchmark ainda recorta o comando final aos limites do espaço de
  ação do cenário.

### HPSTN (`HPSTNPolicy`)

- HPSTN está disponível no runner geral com `--method hpstn`. Sem cenários
  explícitos, executa `NH_env2` a `NH_env5`; `env1`, `env6` e as variantes
  holonômicas não atendem aos requisitos atuais do adaptador.
- O adaptador aceita apenas equipes formadas por robôs circulares e
  diferenciais; cinemática omnidirecional ou formato retangular são rejeitados.
- Usa um lidar 2D simulado por robô, com 180 feixes, alcance de 5 m e campo de
  visão de 180 graus. Se o YAML não possuir lidar, o adaptador cria esse sensor;
  um sensor existente com parâmetros incompatíveis causa erro.
- As features de obstáculos são derivadas das leituras do lidar e limitadas
  pelo raio de observação e por `max_obstacles` do checkpoint (cinco na
  configuração usual). Objetos além do alcance/campo de visão ou descartados
  pelo limite não aparecem nessa parte da observação.
- As features dos outros robôs são calculadas com posições, raios e velocidades
  lidos diretamente do IR-Sim, até `max_neighbors` do checkpoint (cinco na
  configuração usual). Portanto, a observação não é exclusivamente sensorial:
  usa estado privilegiado do simulador para os vizinhos.
- A política é recorrente, treinada por PPO e carregada de um checkpoint; na
  inferência, os pesos não são atualizados. Recebe histórico de três quadros.
  `R_HPSTN`, `O_HPSTN` e `C_HPSTN` podem usar configurações distintas; o
  `config.yaml` do checkpoint controla a arquitetura, limites de features e
  escala das ações.
- A saída da política é normalizada em `[-1, 1]`, escalada conforme o
  checkpoint, convertida de velocidade desejada no referencial da meta para
  comandos diferencial linear/angular e saturada pelos limites `vel_min` e
  `vel_max` de cada robô. O runner registra essas velocidades nativas nas
  mesmas métricas dos demais métodos; não há limitação explícita de aceleração
  por segundo na conversão.
- A geometria de obstáculos é reconstruída a partir dos retornos do lidar e
  codificada em features; não equivale a conhecimento global exato da forma dos
  objetos. O alcance e campo de visão limitados também significam que não há
  garantia de evitar obstáculos ainda não detectados.
- No reset, o adaptador tenta até 100 inicializações para encontrar uma sem
  colisões. Se não encontrar, encerra com erro; isso difere do protocolo de
  reset do benchmark geral.

## Limitações comuns da avaliação

- O benchmark recorta cada comando ao espaço de ação do robô antes de enviá-lo
  ao IR-Sim. A métrica de violação cinemática avalia o comando gerado antes
  desse recorte, comparando-o aos limites de velocidade e, quando configurados
  ou disponíveis no robô, aos limites de aceleração. Portanto, pode contar
  comandos que o simulador não chegou a executar.
- Para ORCA, RVO, S-ORCA e NH-ORCA, a configuração do adaptador exige que todos
  os robôs do cenário tenham a mesma cinemática. VO também exige uma equipe
  omnidirecional. DWA restringe o cenário a um único robô diferencial. HPSTN
  exige uma equipe de robôs circulares diferenciais.
- A lista de métodos registrados no runner geral pode ser consultada com
  `python projects\BENCHMARK\entry.py --help`.
