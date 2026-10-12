# Criar projetos de simulacao e RL

Este guia descreve o padrao para adicionar um algoritmo ou uma nova simulacao
em `projects/`, usando os cenarios YAML compartilhados e o IR-Sim. A regra
central e evitar recriar a simulacao: o IR-Sim carrega o mundo e atualiza os
robos; o Gymnasium oferece a interface padrao de episodios para treinamento.

## Responsabilidades

| Parte | Responsabilidade |
|---|---|
| `environments/` | Arquivos YAML dos mundos: dimensoes, robos, dinamica, objetivos, obstaculos e sensores. |
| `src/gymnasium_env.py` (`IRSimGymEnv`) | Adaptador generico que traduz um YAML do IR-Sim para `reset()`/`step()` do Gymnasium. |
| `projects/<projeto>/` | Configuracao do algoritmo, adaptadores especializados quando necessarios, entrypoints e README do projeto. |
| `entryGym.py` | Orquestrar treinamento RL: criar ambiente/politica/treinador, executar treinamento e salvar checkpoints. |
| `entry.py` | Carregar uma solucao treinada e executa-la/visualiza-la no IR-Sim; nao treina. |

Algoritmos classicos como VO, RVO, ORCA, S-ORCA, NH-ORCA e DWA continuam
usando `entry.py` para executar o planejador. Nao precisam de `entryGym.py`
nem de treinamento RL.

## 1. Reutilizar o adaptador generico

Instale as dependencias base e a dependencia opcional de Gymnasium:

```powershell
pip install -r requirements.txt
pip install -r requirements-gymnasium.txt
```

Crie `IRSimGymEnv` passando o caminho do YAML que deve ser simulado:

```python
from pathlib import Path

import numpy as np

from src.gymnasium_env import IRSimGymEnv

world_path = Path(
    r"environments\circular\homo\holonomic\objects\none\homo_env_2.yaml"
)
env = IRSimGymEnv(
    world_path,
    render_mode=None,  # "human" abre a janela do IR-Sim
    max_episode_steps=1500,
    arrival_threshold=0.2,
    seed=7,
)

try:
    observation, info = env.reset()
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    observation, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()
```

Passe a seed no construtor ou no primeiro `reset`, nao nos dois: neste
adaptador, um `reset(seed=...)` apos criar o ambiente reinicializa a simulacao
IR-Sim para aplicar a seed.

Contrato atual do adaptador generico:

- `reset(*, seed: int | None = None, options: dict | None = None)` retorna
  `(observation, info)`.
- `step(action)` recebe um `numpy.ndarray` de shape `(N, 2)` e retorna
  `(observation, reward, terminated, truncated, info)`.
- `render()` atualiza a visualizacao quando `render_mode="human"`;
  `close()` encerra o IR-Sim. Sempre chame `close()`, de preferencia em
  `finally`.
- A observacao e um dicionario: `robots` tem shape `(N, 8)` com posicao,
  orientacao, objetivo, velocidade e raio; `obstacles` tem shape `(M, 5)` com
  centro, velocidade e raio.
- As duas colunas de acao sao `(vx, vy)` para robo holonomico ou `(v, omega)`
  para robo diferencial. Os limites vem do YAML e devem ser respeitados.
- A recompensa generica premia progresso ate os objetivos, recompensa a
  chegada e penaliza colisao. `terminated` representa fim por sucesso,
  colisao ou termino da simulacao; `truncated` representa o limite de passos.
  `info` inclui `is_success`, `collision`, `goal_distances` e `step`.

Essa observacao e intencionalmente generica, nao um formato universal ideal
para toda rede. Se uma politica exigir outras features, normalizacao,
historico temporal, LiDAR processado, acao normalizada ou uma recompensa
diferente, crie uma classe de ambiente especializada no projeto que envolva
`IRSimGymEnv`. Deixe IR-Sim responsavel pela fisica, estado e colisao; a camada
especializada deve apenas adaptar observacoes, acoes e recompensa.

## 2. Contrato recomendado para um ambiente especializado

Uma classe de ambiente de projeto deve herdar de `gymnasium.Env`, compor
`IRSimGymEnv` e implementar as assinaturas publicas do Gymnasium. Mantenha
`observation_space` e `action_space` coerentes com os valores realmente
retornados e aceitos.

```python
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from src.gymnasium_env import IRSimGymEnv


class MyProjectEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        environment_path: str | Path,
        *,
        render_mode: str | None = None,
        render_interval: float = 0.05,
        max_episode_steps: int = 1500,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.base_env = IRSimGymEnv(
            environment_path,
            render_mode=render_mode,
            render_interval=render_interval,
            max_episode_steps=max_episode_steps,
            seed=seed,
        )
        self.render_mode = render_mode

        # Defina estes espacos de acordo com a observacao e a acao do seu modelo.
        # Exemplo com um vetor de observacao fixo:
        # self.observation_space = gym.spaces.Box(...)
        # self.action_space = gym.spaces.Box(...)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        raw_observation, info = self.base_env.reset(seed=seed, options=options)
        observation = self._adapt_observation(raw_observation)
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        native_action = self._adapt_action(action)
        raw_observation, reward, terminated, truncated, info = (
            self.base_env.step(native_action)
        )
        observation = self._adapt_observation(raw_observation)
        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        self.base_env.render()

    def close(self) -> None:
        self.base_env.close()

    def _adapt_observation(self, observation: dict[str, np.ndarray]) -> Any:
        # Converter do contrato generico para o contrato da politica.
        raise NotImplementedError

    def _adapt_action(self, action: np.ndarray) -> np.ndarray:
        # Validar e converter a acao da politica para (N, 2) nas unidades do IR-Sim.
        raise NotImplementedError
```

O trecho e um esqueleto: substitua os `NotImplementedError` e declare os
spaces durante `__init__`; nao copie os placeholders como implementacao
funcional. Para usar a observacao generica sem conversao, use `IRSimGymEnv`
diretamente em vez de criar uma classe wrapper vazia.

O projeto HPSTN e a referencia para um adaptador especializado: consulte
`HPSTN_proj/hpstn_gym_env.py`. Seu `HPSTNGymEnv` converte o estado/LiDAR do
IR-Sim em features com historico, e limita a acao ao formato esperado pelo
checkpoint. Use essa abordagem apenas quando a arquitetura exigir um contrato
especifico.

## 3. Organizar um projeto RL

Uma estrutura recomendada e:

```text
projects/MyRL_proj/
    README.md
    entry.py            # inferencia/visualizacao no IR-Sim
    entryGym.py         # treinamento RL
    gym_env.py          # somente se precisar de observacoes/acoes especializadas
    policy.py           # ator/politica e inferencia
    trainer.py          # algoritmo de treinamento
```

Nao e obrigatorio criar todas essas classes/arquivos: escolha os modulos que
a arquitetura precisa. Mantenha, porem, treinamento, inferencia e simulacao
bem separados.

### Politica

Defina uma classe que construa a rede, produza acoes a partir da observacao e
saiba serializar/carregar seus pesos. Uma interface minima para inferencia e:

```python
class MyPolicy:
    def act(self, observation, *, deterministic: bool = True):
        """Retorna uma acao valida para env.action_space."""

    def save(self, path) -> None:
        """Salva pesos e metadados necessarios para reconstruir a rede."""

    @classmethod
    def load(cls, path, *, device):
        """Reconstrui a politica e carrega o checkpoint."""
```

O retorno de `act()` deve caber em `env.action_space`; antes de implementar,
decida se a politica recebe observacao generica ou a observacao de um wrapper
especializado. Ao salvar, registre junto aos pesos a configuracao da
arquitetura e, quando relevante, o contrato/normalizacao de observacoes e
acoes.

### Treinador

O treinador recebe um ambiente Gymnasium, coleta episodios usando
`reset()`/`step()`, atualiza a politica e salva checkpoints. Uma assinatura
recomendada e:

```python
class MyTrainer:
    def __init__(self, env, policy, *, device, **algorithm_options) -> None:
        ...

    def train(
        self,
        *,
        total_steps: int,
        seed: int,
        output_dir: str | Path,
        initial_checkpoint: str | Path | None = None,
    ) -> Path:
        """Treina, salva o checkpoint e retorna o caminho salvo."""
```

O trainer pode receber argumentos proprios do algoritmo (por exemplo,
`rollout_steps`, `gamma` ou tamanho de minibatch). Trate `terminated` e
`truncated` como fim de episodio para reiniciar o ambiente, mas preserve a
distincao ao calcular bootstrap/retornos quando o algoritmo a exigir.
Gerencie o fechamento do ambiente no entrypoint, com `try/finally`, para que
treino bem-sucedido ou erro nao deixe janela/simulacao aberta.

### `entryGym.py`: treinamento

O entrypoint de treino deve:

1. Expor argumentos CLI para o caminho do mundo, seed, passos, configuracao
   do algoritmo e pasta de saida.
2. Resolver o caminho YAML e validar entradas antes de criar o ambiente.
3. Criar o ambiente (adaptador generico ou especializado), politica e trainer.
4. Executar `trainer.train(...)` e salvar configuracao/checkpoint.
5. Fechar o ambiente em `finally`.

Exemplo de uso esperado, depois que o projeto tiver sido implementado:

```powershell
python projects\MyRL_proj\entryGym.py --world environments\circular\homo\holonomic\objects\none\homo_env_2.yaml --total-steps 500000 --seed 7
```

O nome `--world` e uma convencao recomendada para aceitar qualquer YAML;
atalhos como `world_ro` podem ser conveniencias adicionais. Resolva caminhos
relativos a partir da raiz do repositorio, nao do diretorio corrente do
terminal, para que o comando funcione de forma consistente.

### `entry.py`: executar politica treinada

O entrypoint de inferencia carrega o checkpoint, cria o ambiente IR-Sim
selecionado e chama `policy.act(observation)` a cada passo:

```python
observation, info = env.reset(seed=args.seed)
for _ in range(args.max_steps):
    action = policy.act(observation, deterministic=True)
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

Ofereca argumentos para checkpoint, YAML, seed, maximo de passos e render.
`entry.py` nao deve iniciar o treinador nem atualizar pesos. Feche o ambiente
em um bloco `finally`.

## 4. Criar e usar cenarios

Os mundos reutilizaveis ficam em `environments/`, nao dentro do codigo do
algoritmo. Organize novos YAMLs seguindo as categorias existentes (por
exemplo, geometria do ambiente, grupo de robos, cinematica e tipo de
obstaculo), e confira primeiro um cenario proximo para manter o formato aceito
pela versao instalada do IR-Sim.

Ao criar um YAML:

1. Defina dimensoes, origem e `step_time` do mundo.
2. Configure quantidade, dimensoes, cinematica, limites de velocidade,
   distribuicao inicial e objetivos dos robos.
3. Configure obstaculos estaticos/dinamicos e sensores necessarios.
4. Garanta que inicio, alvo e obstaculos fazem sentido e nao produzem um
   episodio trivial ou impossivel.
5. Abra o layout sem controlador para inspecionar:

   ```powershell
   python projects\basic_proj\entry.py --list
   ```

   Para adicionar o YAML a lista de previews desse entrypoint, registre-o em
   `SCENARIOS` de `projects\basic_proj\entry.py`, ou crie um runner de preview
   que passe diretamente o caminho a `irsim.make(...)`.
6. Passe o caminho do YAML para `--world` do seu `entryGym.py`; nao e
   necessario copiar o mundo para dentro do projeto.

Use as distribuicoes aleatorias do IR-Sim no YAML quando quiser variar
posicoes iniciais de robos ou obstaculos entre episodios. Passe uma seed para
`reset(seed=...)` para permitir reproducibilidade; se a seed ja foi passada
ao construtor do adaptador, inicie o primeiro episodio com `reset()` sem
repeti-la. Mudancas estruturais (por exemplo, outra quantidade de entidades)
devem ser tratadas como outro YAML/instancia de ambiente, nao como uma
alteracao surpresa no meio do episodio.

### Contagens e variacoes entre cenarios

O `IRSimGymEnv` generico determina o numero de robos `N` e obstaculos `M`
quando e construido. Por isso, suas spaces e shapes `(N, 8)`, `(M, 5)` e
`(N, 2)` sao fixos durante aquela instancia. Para mudar de YAML/contagem,
crie um novo ambiente (normalmente encerre o anterior primeiro); nao troque
silenciosamente o numero de entidades durante um episodio ou entre `reset`s
da mesma instancia.

Uma unica politica so pode aceitar varios cenarios com contagens diferentes
se o contrato de observacao/acao tornar as dimensoes compativeis. Opcoes
comuns sao:

- usar `spaces.Sequence`/mascaras de padding e uma rede que lide com conjuntos
  variaveis, ou definir limites maximos e preencher ate os mesmos shapes;
- treinar uma politica/checkpoint separado por configuracao de contagem;
- restringir o treino a um conjunto de mundos com as mesmas dimensoes.

Se usar padding, inclua mascaras para distinguir entidades reais dos valores
de padding e aplique a mesma regra na coleta, treino e inferencia. Alem do
numero de entidades, confirme que a cinematica, os limites da acao, a escala
das features, o sensor e o significado das observacoes sao compativeis com o
checkpoint. Em particular, o adaptador HPSTN atual tem requisitos proprios e
nao aceita automaticamente todo YAML que o adaptador generico consegue abrir.

## 5. Verificar o ambiente e documentar

Antes de iniciar um treino longo:

- execute o ambiente com um episodio curto e confirme shapes, `dtype`, limites
  das actions, recompensas finitas e condicoes de termino;
- use `gymnasium.utils.env_checker.check_env` no wrapper especializado;
- confira que `reset(seed=...)` e reproduzivel e que `close()` encerra a
  janela/IR-Sim;
- teste o carregamento do checkpoint em `entry.py` com o mesmo contrato de
  observacao/acao usado no treino;
- mantenha `entry.py` e `entryGym.py` usando a mesma implementacao do
  ambiente/adaptador, evitando duplicar a conversao de estado.

Adicione `projects/<MyRL_proj>/README.md` com a descricao do algoritmo,
dependencias, formatos de observacao/acao, cenario usado, comandos de treino e
inferencias, formato/local dos checkpoints e limitacoes conhecidas. Atualize
`README.md` da raiz para incluir o novo projeto.
