# 03 — Validação e execução

Use este fluxo depois de treinar um modelo. Avance das métricas offline ao teste controlado no Minecraft; se encontrar falhas, colete exemplos corrigidos e retreine.

## 1. Métricas offline

```powershell
minerbot validate --model v1_base
```

Para salvar as tabelas do relatório junto aos arquivos do modelo, use `--save-md`. O comando cria ou sobrescreve `workspace/modelos/v1_base/validacao.md`:

```powershell
minerbot validate --model v1_base --save-md
```

O arquivo contém a saída formatada exibida no console, preservada como bloco de texto Markdown.

Por padrão, são avaliadas as sessões inteiras reservadas para validação no primeiro treino. Essas sessões ficam registradas no estado e são reutilizadas em retreinos, permitindo comparar versões sobre o mesmo conjunto. O relatório inclui F1 por tecla, acurácia e erro médio aproximado do mouse, com métricas por sessão/range.

Investigue ranges ou ações com resultados fracos. Para uma avaliação visual da sessão reservada:

```powershell
minerbot validate --model v1_base --replay
```

O replay mostra ações reais em verde e previsões em vermelho. Use Espaço para pausar e Q ou Esc para sair.

É possível avaliar sessões específicas, inclusive sessões de treino, para diagnóstico adicional. Isso não substitui uma avaliação independente. Separe os nomes por vírgula; use `SESSAO:nome` ou `CORRECAO:nome` quando houver nomes ambíguos:

```powershell
minerbot validate --model v1_base --sessions "mina_nova_201_210;SESSAO:mina_ferro_0_50" --replay
```

Sem `--sessions`, continua valendo o conjunto fixo de validação do modelo.

## 2. Teste no Minecraft sem controle

Rode a inferência em tempo real sem enviar teclas ou cliques ao jogo:

```powershell
minerbot play --model v1_base --dry-run
```

Confira se a leitura da tela e as previsões fazem sentido. Verifique também se FOV e sensibilidade do mouse correspondem aos usados na gravação.

## 3. Teste com controle do agente

Quando o comportamento estiver adequado, permita que o modelo controle o jogo:

```powershell
minerbot play --model v1_base
```

`F6` pausa ou retoma o agente sem encerrar o comando; ao pausar, as teclas são soltas. `F8` encerra o agente. Se a janela do Minecraft perder o foco, as teclas são soltas e a execução pausa até o foco voltar. `--no-require-focus` desativa essa proteção para testes sintéticos.

### 3.1. Reset automático da mina (Híbrido)

O reset automático é opcional e fica desabilitado por padrão. Com `--auto-reset`, o agente envia o comando configurado quando o timer periódico vence (300 segundos por padrão) ou quando detecta ociosidade/travamento visual pelo período configurado (12 segundos). Um cooldown de 15 segundos evita disparos repetidos. O reset pausa durante a intervenção F9 do DAgger e quando Minecraft perde o foco.

Calibre primeiro em Shadow Mode para observar os motivos de disparo no console:

```powershell
minerbot play --model v1_base --dry-run --auto-reset --reset-interval 300 --idle-timeout 12
```

Para mudar o comando e o cooldown:

```powershell
minerbot play --model v1_base --auto-reset --reset-command "/mina resetar" --reset-cooldown 15
```

Para executar qualquer comando de chat em intervalo fixo, use `--auto-command` com `--command-interval` (em segundos). O timer conta apenas enquanto o agente controla o jogo com a janela focada; pausa F6, perda de foco e intervenção F9 suspendem a contagem.

```powershell
minerbot play --model v1_base --auto-command "/rankup" --command-interval 60
```

O envio é independente do reset automático e do auto-click. O comando começa a contar após o início do agente e é enviado quando o intervalo vence.

Depois de conferir os logs e calibrar a detecção visual para o servidor, execute com controle real:

```powershell
minerbot play --model v1_base --auto-reset
```

## 4. Correções DAgger

Se o agente falhar em situações específicas, ative a coleta de correções:

```powershell
minerbot play --model v1_base --correct
```

Pressione `F9` para assumir o controle manual. O bot pausa, solta as teclas e grava sua intervenção em `workspace/correcoes/`. Pressione `F9` novamente para encerrar a correção e devolver o controle ao bot.

Cada correção fica vinculada ao modelo que estava em execução. `train` e `finetune` só incluem correções coletadas para o nome do modelo que está sendo treinado; correções de outro modelo são ignoradas. Sessões comuns continuam compartilháveis.

Após coletar correções para `v2_dagger`, treine esse mesmo nome para incorporar os exemplos. Uma correção coletada com `v1_base` não será incluída em `v2_dagger`:

```powershell
minerbot finetune --model v1_base --name v2_dagger --epochs 10 --correction-weight 4.0
```

O parâmetro `--correction-weight` controla a frequência relativa das janelas de correção no treino. Seu padrão é `4.0` e o mínimo é `1.0`; consulte [02 — Treinamento](02-treinamento.md#opcoes-e-divisao-dos-dados) para detalhes.

A nova execução deve passar pelas métricas offline, pelo dry-run e pelo teste controlado. Repita coleta e retreino enquanto identificar falhas relevantes.

---

← [02 — Treinamento](02-treinamento.md) · Próximo: [04 — Dados e workspace](04-dados-e-workspace.md) →
