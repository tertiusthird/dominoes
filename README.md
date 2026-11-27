# Dominó pernambucano em duplas

Simulador, PPO com máscara de ações e PPO recorrente (LSTM) com a mesma máscara
na coleta, na inferência e na atualização. Uma partida completa até 6 pontos é
um episódio. **Um milhão de timesteps não significa um milhão de partidas.**

## Regras implementadas

- Duplo-seis: 28 pedras, sete carros incluindo `0–0`, quatro jogadores, seis
  pedras por jogador e quatro no dorme. Sem compra. Duplas nos assentos 0/2 e 1/3;
  os assentos 0,1,2,3 seguem o sentido anti-horário.
- Jogar é obrigatório quando possível. Sem jogada legal, passa. Quatro passes
  consecutivos fecham a mão: vence a menor soma **individual**. Mínimos iguais
  apenas entre parceiros não são empate; entre duplas são empate.
- Batida normal 1, carro 2, lá e lô 3, cruzada 4. Classificação usa as cabeças
  anteriores à última pedra. Categorias não acumulam.
- Empate não pontua. Dobra o multiplicador, inclusive após empates consecutivos.
  O multiplicador vale para todas as pontuações, inclusive seis carros, e volta
  a 1 após uma pontuação resolvida. Vence quem alcançar pelo menos 6 pontos.
- Cinco carros permitem escolher manter ou redistribuir. Redistribuir preserva
  o direito/procedimento de saída e o multiplicador.
- Seis carros dão 1 ponto vezes o multiplicador, encerram a mão e, se a partida
  continuar, dão à dupla premiada a saída da próxima mão.
- Primeira mão e mão após empate: consulta pelo maior carro, do `6–6` ao `0–0`;
  o portador precisa jogá-lo. Consultas negativas revelam que o carro está no dorme.
- Após uma pontuação, a dupla vencedora escolhe quem abre e a pedra de abertura.
  A pode ceder para B; B pode devolver uma vez; A então precisa abrir.

**Convenção de simulação:** uma prioridade aleatória e independente das mãos
define qual parceiro recebe primeiro a oportunidade de abrir/ceder. Isso aproxima
a iniciativa espontânea na mesa sem usar tempo de resposta como comunicação.
Resultados sobre abertura devem ser interpretados sob essa convenção.

## Instalação nesta H200

Driver 570 / CUDA máxima 12.8: use o build cu128, não o PyTorch mais recente com
CUDA 13.2. Python 3.12 foi usado na validação.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Execute os módulos da raiz do repositório. As bibliotecas de treino estão
fixadas porque a política recorrente estende métodos internos do SB3-Contrib.

## Medir antes de escolher o paralelismo

```bash
.venv/bin/python -m domino.benchmark \
  --n-envs 8 16 32 64 --device cuda --updates 10 \
  --output runs/benchmark.json
```

O benchmark mede simulação e treino com atualizações completas após aquecimento.
É contra heurísticas: autoconfronto, checkpoints e avaliação têm custo adicional.
`matches_per_second * 10800` projeta três horas de execução nessas condições,
sem contar instalação, inicialização ou o próprio benchmark.

Medição inicial nesta H200, com afinidade de 16 CPUs, `n_steps=128`, batch 1024,
quatro épocas por atualização e cinco atualizações medidas:

| Ambientes/processos | PPO simples, partidas/s | PPO recorrente, partidas/s |
|---:|---:|---:|
| 16 | 88 | 64 |
| 32 | 262 | 173 |
| 64 | 358 | 219 |

São benchmarks curtos contra `counts`, disponíveis em
`runs/benchmark_optimized_cuda.json`. No piloto com autoconfronto, a taxa foi
menor e houve aquecimento/carregamento de modelos. O trecho de 8.000 a 11.000
partidas levou 67,9 s incluindo esse custo; o último intervalo completo de 15 s
chegou a cerca de 82 partidas/s. Para planejar uma sessão, reserve margem e use
o limite de tempo; não extrapole só o melhor número da tabela.

## Treinamento

```bash
# Meta de um milhão de partidas OU 2,5 horas, o que chegar primeiro.
.venv/bin/python -m domino.train \
  --algorithm recurrent --device cuda --n-envs 64 \
  --matches 1000000 --hours 2.5 --output runs/recurrent

# Controle sem memória recorrente.
.venv/bin/python -m domino.train \
  --algorithm ppo --device cuda --n-envs 64 \
  --matches 1000000 --hours 2.5 --output runs/ppo

# Retomar: a meta conta também as partidas já registradas no checkpoint.
.venv/bin/python -m domino.train \
  --algorithm recurrent --resume runs/recurrent/latest \
  --device cuda --n-envs 32 --hours 1 --output runs/recurrent
```

Por padrão há autoconfronto: 50% das partidas usam uma versão congelada para os
outros três assentos; as demais usam `counts`. O aprendiz alterna aleatoriamente
entre os quatro assentos. Os workers mantêm estados LSTM separados por jogador
e reiniciam esses estados a cada partida. As oito versões mais recentes compõem
o pool; arquivos antigos permanecem válidos para workers que ainda os usam.
Use `--no-selfplay` para medir ou treinar somente contra heurísticas.

Recompensa: 0 durante a partida, +1 pela vitória da dupla e -1 pela derrota;
`gamma=1`. Não há bônus adicional por tipos de batida, passes ou descarte de pintas.
O placar e o multiplicador entram na observação.

O treino salva `latest.zip` e metadados a cada 120 segundos, avalia a cada 300
segundos e guarda `best.zip` pela validação. SIGINT/SIGTERM solicitam parada com
checkpoint. A sessão também pode parar no meio de um rollout; as decisões dessa
coleta parcial não entram numa nova atualização. Contadores incluem essas partidas.
O limite de tempo é verificado durante a coleta e pode ultrapassar ligeiramente
durante uma atualização, avaliação ou salvamento. Retomada preserva pesos,
otimizador e contador de timesteps; não promete reprodução bit a bit de workers/RNG.
Os parâmetros internos de PPO de um checkpoint são preservados ao retomar.
O PID fica em `train.pid`; o andamento fica em `metrics.jsonl`:

```bash
tail -f runs/recurrent/metrics.jsonl
```

Nesta implementação inicial, o piloto concluiu 11.000 partidas. No teste separado
de 1.024 partidas, o último checkpoint venceu 45,6% (IC 95%: 42,6–48,7%), contra
41,6% (38,6–44,6%) do jogador aleatório, ambos com parceiro `counts` contra dois
adversários `counts`. É uma comparação inicial, sem prova de superioridade sobre
as heurísticas ou entre sementes de treinamento. A continuação foi configurada
para até 500.000 partidas totais ou duas horas, com 64 ambientes.

## Avaliação, curva e reprodução

```bash
.venv/bin/python -m domino.evaluate \
  --checkpoint runs/recurrent/best --device cuda --matches 10000 \
  --output runs/recurrent/test.json

# Dupla com o modelo nos dois assentos; cada um mantém seu estado privado.
.venv/bin/python -m domino.evaluate \
  --checkpoint runs/recurrent/best --partner runs/recurrent/best \
  --device cuda --matches 1000 --output runs/recurrent/pair_test.json

.venv/bin/python -m domino.report runs/recurrent

# Guardar decisões e observações para análise de estratégias.
.venv/bin/python -m domino.evaluate \
  --checkpoint runs/recurrent/best --matches 16 \
  --replay-dir runs/recurrent/replays
.venv/bin/python -m domino.replay runs/recurrent/replays/match_000001.json
```

O modelo vê sua mão, pedras jogadas por assento, cabeças, contagens públicas,
ausências deduzidas dos passes, consultas públicas de carros, contexto da saída,
placar, multiplicador e os últimos 12 eventos públicos da mão. Resumos acumulados
preservam pedras jogadas e ausências; a ordem anterior aos 12 eventos não é
integralmente preservada no PPO simples. LSTM carrega memória entre decisões.
Nenhuma política recebe mãos alheias ou o dorme secreto. As pedras restantes só
são reveladas no fechamento e registradas no resultado para auditoria.

`metrics.jsonl` separa partidas, mãos, ações totais e timesteps do aprendiz.
Avaliações usam sementes fixas de validação (1.000.000); teste final usa outra
faixa (2.000.000). Cotas iguais por ambiente evitam favorecer episódios curtos.
O relatório exporta CSV, resumo JSON e curva PNG com IC 95% de Wilson. Repetir
a mesma validação ajuda comparar checkpoints; seu melhor resultado não substitui
um teste independente nem múltiplas sementes de treinamento.

As primeiras análises podem relacionar ações a mão/placar e comparar modelos.
Os logs não demonstram causalidade nem provam uma estratégia ótima. Comparações
contrafactuais com amostragem de mãos ocultas ainda são uma etapa posterior.

## TensorBoard ao vivo

O exportador acompanha o JSONL em um processo separado. Pode importar todo o
histórico e continuar recebendo métricas sem reiniciar o treinamento. O eixo X
padrão é **partidas completas de treinamento**, inclusive nas curvas de avaliação;
`eval_matches` é a amostra usada para estimar a vitória, não o eixo da curva.

```bash
# Já incluído em requirements.txt; também disponível como extra monitoring.
.venv/bin/python -m pip install 'tensorboard>=2.19,<3'

# Terminal 1: histórico + atualizações a cada dois segundos.
.venv/bin/python -m domino.tensorboard \
  --runs runs/recurrent runs/recurrent_pilot \
  --logdir runs/tensorboard --follow

# Terminal 2: painel local.
.venv/bin/tensorboard --logdir runs/tensorboard \
  --host 127.0.0.1 --port 6006 --reload_interval 5
```

Abra `http://127.0.0.1:6006` na instância. Para acessar de outra máquina,
encaminhe a porta 6006 pelo SSH ou pela interface do provedor da H200. Exemplo
de túnel, substituindo usuário e host:

```bash
ssh -L 6006:127.0.0.1:6006 usuario@host-da-h200
```

Métricas principais:

| Grupo | O que acompanhar |
|---|---|
| `evaluation/win_rate`, `ci95_lower`, `ci95_upper` | Força contra dois `counts`, com parceiro `counts` e sementes fixas. |
| `rollout/recent_win_rate` | Vitória nas últimas 2.000 partidas do treino, com mistura de adversários variáveis. |
| `train/entropy`, `approx_kl`, `clip_fraction` | Exploração e tamanho das mudanças da política. |
| `train/value_loss`, `explained_variance` | Qualidade do crítico. |
| `speed/matches_per_second` | Taxa média da execução atual, incluindo avaliações e aquecimento. |
| `evaluation/hand_endings/*` | Distribuição dos desfechos das mãos, incluindo ambas as duplas. |

As métricas do PPO vêm dos registros periódicos de 15 segundos: o painel usa a
última atualização registrada em cada intervalo. Eventos antigos sem timestamp
absoluto recebem o horário de importação; seu eixo de partidas permanece correto.
O cursor é persistido após flush, permite retomar o exportador e ignora linhas
que ainda não foram completamente escritas. Use outro `--logdir` se quiser trocar
o eixo para `--axis timesteps`. Sem `--follow`, faz somente uma importação.

O painel e o exportador ficam separados do processo de treino. MLflow pode ser
adicionado depois para catalogar experimentos, sementes, configurações de reward
e checkpoints; nesta primeira rodada, TensorBoard oferece o acompanhamento visual.

## Diagnosticar um platô

Um win rate próximo de 50% contra versões recentes do próprio modelo não mede
progresso absoluto. Compare snapshots imutáveis contra os mesmos tipos de
adversário e parceiro, e compare também as ações amostradas com o modo determinístico:

```bash
.venv/bin/python -m domino.diagnose \
  --checkpoints runs/recurrent_pilot/latest runs/recurrent/best \
  --matches 2048 --seed 3000000 --output runs/diagnostics/comparison.json

# Controle positivo em CPU: mesma dimensão de estado/ações, tarefa simples conhecida.
.venv/bin/python -m domino.sanity --steps 20000
```

O diagnóstico compara faixas de sementes iguais; as trajetórias e os sorteios
posteriores podem divergir porque as ações mudam o consumo de aleatoriedade.
Os intervalos exibidos são marginais de Wilson, sem alegação de teste pareado.
O controle positivo verifica aprendizado em uma tarefa simples e não demonstra
que o modelo aprendeu dominó. Na primeira execução, os dois PPOs atingiram 100%
de acerto nesse controle em 20.096 passos.

Há uma opção experimental de reward por potencial, mantendo o objetivo original:

```text
Phi(s) = 0.5 × (placar da dupla − placar adversário) / 6
Phi(terminal) = 0
r'(s,a,s') = r(s,a,s') + Phi(s') − Phi(s)
```

Com gamma=1, a soma das recompensas modificadas é o resultado (+1/-1) menos o
potencial inicial, que não depende das ações. Não há bônus líquido por produzir
cruzada. O propósito é testar se sinais intermediários ajudam o aprendizado;
essa propriedade matemática não garante melhora do PPO em orçamento finito.

```bash
# Controle: continuação de 20 mil partidas novas contra referências fixas.
.venv/bin/python -m domino.train \
  --algorithm recurrent --resume runs/recurrent_pilot/latest --device cuda \
  --n-envs 32 --matches 31000 --hours 0.15 --no-selfplay \
  --reward-mode terminal --output runs/ablation_terminal_fixed

# Experimento: mesmo checkpoint e orçamento, mudando somente o reward.
.venv/bin/python -m domino.train \
  --algorithm recurrent --resume runs/recurrent_pilot/latest --device cuda \
  --n-envs 32 --matches 31000 --hours 0.15 --no-selfplay \
  --reward-mode potential --potential-scale .5 --output runs/ablation_potential_fixed
```

`rollout/forced_action_fraction` mostra a proporção de passos com somente uma
ação legal. `rollout/nonzero_reward_fraction` mede a frequência do sinal de reward.
O treino original permanece com reward terminal. Avaliações sempre usam a vitória
real até 6 pontos, inclusive para modelos treinados com potencial.

### Cooperação e vantagem em quantidade de pedras

Nesta variante experimental, "estar na frente" significa ter menos pedras e estar
mais perto de bater. O potencial da dupla considera:

- Vantagem do finalizador: menor mão adversária menos a menor mão da própria dupla,
  dividido por 6, com peso 0,06.
- Avanço conjunto: total de pedras adversárias menos o total da própria dupla,
  dividido por 12, com peso 0,02.
- O potencial de placar já descrito, com peso padrão 0,5.

Os dois parceiros recebem o mesmo potencial; a outra dupla recebe o oposto.
São usadas apenas contagens públicas. Não se consulta a mão do parceiro para
estimar suas opções de encaixe. A diferença de potencial é somada ao reward base
de vitória/derrota, e o potencial terminal é zero, preservando o objetivo da partida.

Exemplos testados, com assentos [0,1,2,3] e dupla 0/2, sem mudança de placar:

| Sequência | Contagens antes → depois | Ajuste cooperativo |
|---|---|---:|
| 0 joga; 1 passa; 2 joga e fica na frente; 3 passa | [3,2,2,3] → [2,2,1,3] | +0,0133 |
| 0 joga; 1 e 2 passam; 3 joga e fica na frente | [4,3,2,2] → [3,3,2,1] | −0,0100 |
| 0 joga; 1, 2 e 3 passam | [2,4,5,4] → [1,4,5,4] | +0,0117 |

No último caso, uma nova jogada de 0 produz seu próprio avanço. Não há pagamento
repetido apenas por ver passes. Se 3 jogar mas continuar atrás do nosso finalizador,
a sequência não recebe automaticamente uma penalidade. A quantidade de pedras é
um sinal auxiliar: o fechamento continua sendo decidido pela soma de pintas.

```bash
.venv/bin/python -m domino.train \
  --algorithm recurrent --resume runs/recurrent_pilot/latest --device cuda \
  --n-envs 32 --matches 31000 --hours 0.15 --no-selfplay \
  --reward-mode team_potential --potential-scale .5 \
  --lead-weight .06 --balance-weight .02 --output runs/ablation_team_potential
```

Essa opção foi implementada e testada; não substitui o treino original. O teste
anterior com potencial **somente de placar** não resolveu o platô: após 20 mil
partidas adicionais, no teste separado de 2.048 partidas, o controle terminal
venceu 46,8%, e o potencial de placar venceu 45,1%. Esses resultados são de uma
única semente de treinamento; não demonstram superioridade do sinal alternativo.
O potencial cooperativo exige sua própria avaliação antes de ser adotado.

## Imitação antes do PPO

O currículo gera demonstrações do bot `counts`, ensina suas escolhas à mesma
política LSTM usada pelo PPO e compara duas inicializações sob condições iguais.
Não precisa de partidas humanas nem de consultar mãos ocultas.

```bash
# Coleta + imitação + crítico + dois braços PPO + testes finais.
.venv/bin/python -m domino.curriculum \
  --output runs/curriculum_counts_20261125 \
  --dataset runs/demonstrations_counts_20261125 --device cuda \
  --train-matches 6000 --validation-matches 750 --test-matches 750 \
  --epochs 20 --critic-epochs 3 --workers 8 \
  --n-envs 32 --ppo-matches 200000 --ppo-hours 1

# TensorBoard: o currículo escreve os eventos da imitação diretamente e inicia
# um exportador para os dois PPOs. O servidor fica em processo separado.
.venv/bin/tensorboard --logdir runs/tensorboard \
  --host 127.0.0.1 --port 6006 --reload_interval 5
```

Os exemplos guardam sequências completas, separadas por partida e assento. As
faixas de sementes de treino, validação e teste são distintas. A observação é a
mesma do ambiente: nenhuma mão alheia ou pedra secreta aparece nos rótulos ou nas
entradas. O desfecho da partida, conhecido depois, serve como alvo do crítico.
Todos os turnos passam pela LSTM, inclusive os obrigatórios. A perda do ator e
a precisão consideram somente decisões com pelo menos duas ações legais.
Os empates do professor formam uma distribuição uniforme sobre todas as melhores
ações. Uma previsão conta como correta se pertence a esse conjunto.

A validação escolhe o ator com menor entropia cruzada. Depois, o crítico é
ajustado aos resultados das demonstrações com pesos do ator preservados. Seu
checkpoint é escolhido pela MSE de validação. O teste de concordância e o teste
jogando usam dados separados e não selecionam checkpoints. A vitória continua
sendo a da dupla na partida até seis pontos.

O currículo só inicia PPO se a precisão de validação do ator escolhido atingir
`--minimum-accuracy` (90% por padrão). Caso contrário, registra `quality_gate`
em `status.json`; não escala silenciosamente uma imitação insuficiente. Os dois
braços usam parceiro/adversários `counts`, sem autoconfronto, reward terminal,
mesma semente, hiperparâmetros e orçamento. Um parte do zero e o outro copia os
pesos do ator e crítico supervisionados. Os otimizadores e contadores são novos.
Isso é um controle de inicialização; uma semente não estabelece superioridade
geral nem uma estratégia ótima. As mesmas sementes não implicam jogos pareados,
porque escolhas distintas alteram o consumo de aleatoriedade do ambiente.

`status.json` informa a etapa e os PIDs. Os arquivos `imitation.log`,
`ppo_imitation.log` e `ppo_control.log` guardam a saída dos processos. Cada braço
mantém seus checkpoints e avaliações. Ao fim, um teste com sementes independentes
é salvo em `independent_test.json` de cada braço. O diretório do currículo não é
sobrescrito: escolha outro `--output` para uma repetição.

No TensorBoard, `imitation/imitation/validation_accuracy` mede concordância em
decisões reais; `imitation/critic/validation_mse` mede o ajuste do crítico. A
imitação usa **épocas** no eixo X; os dois PPOs usam **partidas novas**. Não compare
esses eixos como se fossem a mesma quantidade de experiência. A coleta aparece
em `collection/collected_matches`. A imitação mantém o PID em `train.pid` e
checkpoints `best_actor`, `best` (com crítico) e `latest`.

Os módulos também podem rodar separadamente:

```bash
.venv/bin/python -m domino.imitation --device cuda --output runs/imitation_counts
.venv/bin/python -m domino.train --algorithm recurrent --device cuda \
  --warm-start runs/imitation_counts/best --no-selfplay --n-envs 32 \
  --matches 200000 --hours 1 --output runs/ppo_from_imitation
```

`--warm-start` transfere pesos compatíveis para um PPO novo; `--resume` retoma
também o otimizador e os hiperparâmetros do checkpoint. São opções mutuamente
exclusivas. `--gae-lambda` permite testar o crédito de longo prazo em execuções
novas ou com warm-start; uma retomada mantém o valor salvo. O currículo usa 0,95
nos dois braços para isolar a inicialização. A opção também existe no currículo
para repetir a comparação com outro lambda, sem misturar os resultados.

## Experimentos v2: decisões, dupla e crítico centralizado

A avaliação atual separa a aleatoriedade dos bots, distribuições e iniciativa de
abertura. As distribuições de cada partida de teste seguem sementes explícitas,
com resultados individuais guardados para comparações pareadas. O protocolo tem
`seed_schedule_version=2`: não compare percentuais antigos como se fossem jogos
idênticos. Replays novos registram `engine_rng_version=2`; o verificador mantém
suporte aos replays antigos, sem esse campo.

`domino.train --decision-only` usa escolhas com pelo menos duas ações legais na
normalização das vantagens, perda do ator, entropia, KL e clipping. Todos os
turnos continuam na LSTM, no GAE e na perda do crítico. A configuração padrão
preserva o PPO anterior, permitindo uma comparação controlada.

`domino.team_train` coleta os dois parceiros com uma política compartilhada e
memórias independentes. Cada atualização usa partidas completas de uma versão
fixa da política. Cada jogador recebe o mesmo resultado da dupla (+1/-1), em sua
própria sequência. Gamma é 1. Há clipping de PPO, interrupção por KL e gradientes
limitados. Não se adicionam bônus por passes ou cruzadas.

O ator usa a observação privada/pública anterior, contagens derivadas e descritores
das jogadas candidatas. `--centralized` fornece mãos e dorme atuais exclusivamente
a um crítico separado. `--no-centralized` substitui essa entrada por zeros.
`--belief-coef .05` ensina uma cabeça auxiliar a prever a presença dos números
nos outros três jogadores, usando as mãos reais apenas como alvos de treinamento.
`--belief-coef 0` desativa sua contribuição ao gradiente. Não há observação da
mão alheia nem compartilhamento de memória entre parceiros durante a partida.

O bot `tactical` usa passes, contagem, estado do parceiro e uma aproximação
fracionária das cartas possíveis, incluindo as quatro posições do dorme. Não é
um posterior exato nem um professor comprovadamente superior: o primeiro teste
com 2.048 partidas deu 45,0% contra `counts`, com parceiro `counts`. Por isso,
a bateria usa a imitação anterior de `counts` como inicialização e mantém
`tactical` somente como referência adicional de avaliação.

`search` é outro professor experimental, restrito aos finais: amostra mãos
compatíveis com contagens, passes e dorme conhecido, compara as mesmas jogadas em
24 distribuições e simula o restante da mão com bots `counts`. A utilidade estima
a probabilidade de vencer até seis pontos, considerando o placar e multiplicador.
A amostragem por emparelhamento e a estimativa das mãos futuras são aproximações.
Não há acesso às mãos reais dos adversários. Este professor é avaliado à parte;
não modifica os braços congelados da bateria.

```bash
.venv/bin/python -m domino.evaluate --baseline search --matches 4096 \
  --seed 8300000 --output runs/team_v2/search_teacher_validation.json

# Usar somente após avaliar a força do professor. Escolha um dataset novo:
# o manifesto registra a versão do gerador e não reutiliza silenciosamente v1.
.venv/bin/python -m domino.imitation --teacher search \
  --warm-start runs/curriculum_counts_20261125/imitation/best \
  --dataset runs/demonstrations_search_v2 --output runs/imitation_search_v2 \
  --train-matches 1024 --validation-matches 128 --test-matches 128 --device cuda
```

A transferência `--warm-start-actor` preserva exatamente o ator recorrente SB3:
os pesos de entrada dos novos descritores e a última camada que pontua candidatos
começam zerados. O crítico novo recebe aquecimento separado com resultados de
demonstrações. O teste verifica a igualdade das probabilidades antes da atualização.
Checkpoints da dupla são `.pt` com metadados `.json`; PPO SB3 continua em `.zip`.

```bash
# 12 braços SB3: quatro configurações x três sementes; 20 mil partidas cada.
# 9 braços de dupla: local, central, central+contagem x três sementes;
# 8.192 partidas cada. Limite global de 2,5 horas.
.venv/bin/python -m domino.experiments --output runs/experiments_v2_seeded \
  --hours 2.5 --sb3-matches 20000 --team-matches 8192 \
  --seeds 42 43 44 --n-envs 32 --device cuda

.venv/bin/python -m domino.experiment_report runs/experiments_v2_seeded --follow

# Treino em dupla isolado, com duas políticas privadas do mesmo ator.
.venv/bin/python -m domino.team_train --output runs/team_standalone \
  --warm-start-actor runs/curriculum_counts_20261125/imitation/best \
  --centralized --belief-coef .05 --gae-lambda .99 --device cuda

# Dupla inteira contra a referência, com decisões determinísticas em ambos.
.venv/bin/python -m domino.team_evaluate \
  --checkpoint runs/team_standalone/latest --opponent counts --matches 4096 \
  --output runs/team_standalone/duo_test.json --device cuda
```

O supervisor congela o código em `source/`, registra hashes e mantém `status.json`,
`summary.json`, logs por processo e PIDs.
O monitor produz `health.json`, `analysis.json` e `learning_curves.png`;
comparações pareadas usam bootstrap alinhado por semente/assento. O resumo de
validação informa média e faixa entre sementes. Há poucas sementes e múltiplas
configurações: os resultados são exploratórios e precisam de confirmação.
Checkpoint `best` usa validação; testes independentes avaliam `latest` ao final.
Os testes não selecionam checkpoints. Contagens de partidas de dupla e de um
aprendiz não representam a mesma quantidade de decisões; compare também tempo
e timesteps. O bloco de dupla usa sequências completas e um crítico diferente,
portanto sua comparação com SB3 não isola somente a presença do parceiro.

TensorBoard: o servidor existente pode continuar em `http://localhost:6006`.
As curvas ficam em `<nome-do-experimento>/team/` e `<nome-do-experimento>/sb3/`,
dentro de `runs/tensorboard`, separadas dos pilotos anteriores.
O monitor grava o estado no disco e segue até o supervisor terminar. Para parar
com checkpoint, envie SIGTERM ao PID em `supervisor.pid`; a parada é cooperativa
e pode aguardar a coleta ou avaliação em andamento. Retomada de um treino em dupla
preserva pesos/otimizador e exige os mesmos hiperparâmetros centrais; não promete
reprodução bit a bit do RNG. A liga opcional `--league` mistura 25% de adversários
congelados com marcos antigos e versões recentes, mas fica desligada nas ablações.

## Arquivos

- `domino/game.py`: regras, pontuação, distribuição e histórico reproduzível.
- `domino/observation.py`: construção da informação privada/pública permitida.
- `domino/env.py`, `bots.py`, `vector.py`: ambiente, referências e paralelismo.
- `domino/policies.py`: PPO, LSTM mascarada, checkpoints e otimização em lote.
- `domino/train.py`, `benchmark.py`, `evaluate.py`: execução e medição.
- `domino/report.py`, `replay.py`: evolução e auditoria de partidas.
- `domino/tensorboard.py`: histórico e acompanhamento ao vivo sem reiniciar o treino.
- `domino/diagnose.py`, `sanity.py`: comparação de snapshots e controle positivo.
- `domino/rewards.py`: potencial cooperativo por contagens públicas.
- `domino/imitation.py`: demonstrações, supervisão recorrente e crítico separado.
- `domino/curriculum.py`: execução supervisionada e comparação PPO controlada.
- `tests/`: regras, privacidade, reprodução, máscaras, gradientes e retomada.
