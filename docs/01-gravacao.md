# 01 — Gravação de dados

O modelo aprende com exemplos do seu próprio modo de jogar. Grave sessões representativas no mundo ou mina em que pretende usar o agente.

## Preparar o Minecraft

O MinerBot captura a tela e reduz a imagem para `256x144` (16:9). Mantenha FOV e sensibilidade do mouse (`mouseSensitivity`) consistentes entre gravação e execução: o modelo prevê deslocamentos relativos do mouse. Durante `minerbot play`, o programa lê o `options.txt` e avisa se `fov`, `mouseSensitivity` ou `rawMouseInput` divergirem dos valores registrados.

Abra o Minecraft Java no mundo desejado. Para melhores comparações, mantenha também resolução e interface consistentes.

## Gravar uma sessão

```powershell
minerbot record --name mina_ferro_0_50
```

Para começar pausado:

```powershell
minerbot record --name mina_ferro_51_100 --paused
```

A gravação ocorre a 20 Hz e sincroniza frames RGB, teclas `[W, A, S, D, Space, Shift, LMB]` e deslocamento físico do mouse via Raw Input.

| Atalho | Ação |
| --- | --- |
| `F6` | Pausa ou retoma a gravação. |
| `F7` | Descarta os últimos cinco segundos ainda no buffer. |
| `F8` ou `Ctrl+C` | Encerra e salva a sessão. |

As sessões são salvas em `workspace/sessoes/<nome>/frames.h5`.

## Boas práticas e cobertura

Prefira várias sessões curtas e limpas. Pause antes de abrir inventário ou chat e descarte trechos indesejados com `F7`. Use o sufixo `_inicio_fim` para identificar o range da mina, por exemplo `mina_ferro_0_50` e `mina_ferro_51_100`.

Confira os dados disponíveis:

```powershell
minerbot status
minerbot sessions coverage
```

Cobertura resume sessões, frames e duração por range inferido do nome; o comando não balanceia os dados. Grave exemplos que representem as situações e variações que espera encontrar. Para avançar ao treinamento, consulte [02 — Treinamento](02-treinamento.md).

---

[README](../README.md) · Próximo: [02 — Treinamento](02-treinamento.md) →
