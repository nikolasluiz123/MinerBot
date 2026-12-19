# Validação e correções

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
minerbot validate --model v1_base --session mina_nova_201_210 --session SESSAO:mina_ferro_0_50 --replay
```

Sem `--session`, continua valendo o conjunto fixo de validação do modelo.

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

`F8` encerra o agente e solta as teclas. Se a janela do Minecraft perder o foco, as teclas são soltas e a execução pausa até o foco voltar. `--no-require-focus` desativa essa proteção para testes sintéticos.

## 4. Corrigir falhas com DAgger

Se o agente falhar em situações específicas, ative a coleta de correções:

```powershell
minerbot play --model v1_base --correct
```

Pressione `F9` para assumir o controle manual. O bot pausa, solta as teclas e grava sua intervenção em `workspace/correcoes/`. Pressione `F9` novamente para encerrar a correção e devolver o controle ao bot.

Após coletar correções, retreine para incorporar os exemplos e repita a validação desde o início:

```powershell
minerbot finetune --model v1_base --name v2_dagger --epochs 10 --correction-weight 4.0
```

`--correction-weight` controla a frequência relativa com que janelas das sessões de correção entram no treino. O padrão é `4.0`: cada janela de correção recebe quatro vezes o peso de amostragem de uma janela normal. Aumente o valor para priorizar mais as correções ou reduza-o para aproximar o treino do equilíbrio normal; o mínimo permitido é `1.0`.

A nova execução deve passar pelas métricas offline, pelo dry-run e pelo teste controlado. Repita coleta e retreino enquanto identificar falhas relevantes.
