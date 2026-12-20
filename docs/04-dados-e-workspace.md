# 04 — Dados e workspace

MinerBot mantém dados gravados, correções e artefatos de modelos em `workspace/`, ou no caminho definido por `MINERBOT_WORKSPACE`.

## Estrutura

```text
workspace/
├── sessoes/<nome>/
│   ├── frames.h5
│   └── state.json
├── correcoes/<nome>/
│   ├── frames.h5
│   └── state.json
└── modelos/<nome>/
    ├── best_model.pt
    ├── last_checkpoint.pt
    └── state.json
```

`frames.h5` guarda frames e rótulos sincronizados de teclas e mouse. `best_model.pt` contém os pesos do checkpoint com melhor perda de validação. `last_checkpoint.pt` preserva o estado necessário para retomar um treino interrompido, incluindo pesos, otimizador, scheduler, scaler e contadores.

## O `state.json` do modelo

O arquivo `workspace/modelos/<nome>/state.json` é o registro legível do experimento. Ele não contém os pesos do modelo; esses ficam nos arquivos `.pt`. Os campos principais incluem:

- **Identidade e andamento:** `name`, `stage`, `current_epoch`, `total_epochs`, `best_epoch`, `stopped_early` e `error_message`.
- **Configuração:** `config`, incluindo backbone, épocas, batch, taxa de aprendizado, tamanho da sequência, seed e paciência de parada antecipada.
- **Dados usados:** `sessions_used`, `training_sessions`, `validation_sessions` e `split_seed`. Os conjuntos são identificados por tipo e nome, por exemplo `SESSAO:mina_ferro_0_50` ou `CORRECAO:ajuste_01`.
- **Resumo do dataset:** `dataset_summary` registra contagens de sessões, frames e janelas, sequência/stride e contagem de frames por sessão.
- **Histórico do treino:** `last_train_loss`, `last_val_loss`, `best_val_loss`, `epochs_without_improvement`, `training_duration_seconds` e `epoch_history` (perdas, taxa de aprendizado e duração por época).
- **Contexto:** `parent_model` para fine-tuning e `mc_options` com configurações do Minecraft observadas.
- **Auditoria:** `created_at` e `updated_at`.

Os nomes de campos seguem o schema serializado pelo pacote; versões futuras podem acrescentar campos. O estado é atualizado durante o treino e gravado de forma atômica, reduzindo a chance de deixar um JSON parcial se o processo for interrompido.

## Estado das sessões

Cada sessão ou correção também tem `state.json`. Ele registra nome/tipo, etapa (`RECORDING`, `RECORDED`, `LOCKED` etc.), quantidade de frames, duração e metadados da gravação. Durante o treino, as sessões participantes ficam temporariamente em `LOCKED` para evitar alterações concorrentes.

Use `minerbot status` para uma visão resumida do workspace. Preserve `state.json` junto dos arquivos correspondentes; ele permite ao CLI identificar sessões utilizáveis e interpretar o estado dos modelos.

## Desbloquear sessões

Durante o treinamento, as sessões participantes ficam temporariamente em `LOCKED` para evitar alterações concorrentes. Se o processo for interrompido antes de liberar as sessões, desbloqueie as necessárias pelo nome:

```powershell
minerbot sessions unlock --sessions "mina_ferro_0_50"
```

Para desbloquear todas as sessões bloqueadas:

```powershell
minerbot sessions unlock --all
```

Para desbloquear várias sessões específicas, separe os nomes por ponto e vírgula: `minerbot sessions unlock --sessions "mina_ferro_0_50;mina_ouro_0_50"`.

Confira o resultado com `minerbot status`. Para voltar à etapa de validação e execução, consulte [03 — Validação e execução](03-validacao-e-execucao.md).

## Renomear sessões

Passe um ou mais pares `nome_antigo=nome_novo`, separados por ponto e vírgula:

```powershell
minerbot sessions rename "mina_ferro_0_50=mina_ferro_0_50_v2;mina_ouro_0_50=mina_ouro_0_50_v2"
```

O comando rejeita nomes de origem repetidos, destinos repetidos, sessões inexistentes ou ambíguas e destinos que já existam. Sessões `LOCKED` não podem ser renomeadas. Ao concluir, move os dados e atualiza as referências exatas em `sessions_used`, `training_sessions` e `validation_sessions` de todos os modelos. Correções também podem ser renomeadas pelo nome atual gerado pelo MinerBot.

---

← [03 — Validação e execução](03-validacao-e-execucao.md) · [README](../README.md)
