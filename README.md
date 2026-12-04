<div align="center">

# 🎙️ Higgs Studio 2

### Estúdio local de síntese e clonagem de voz com interface estilo Speech Studio.

**Clonagem de voz com biblioteca local · Multi-idiomas · Controle de emoção, estilo, prosódia e efeitos · Geração em lote por personagem com exportação em WAV ou MP3 — tudo rodando na sua própria GPU.**

*Um fork evoluído do projeto original [Higgs Studio](https://github.com/sjfischr/higgs-studio), baseado no modelo [Higgs Audio v3 TTS](https://huggingface.co/bosonai/higgs-tts-3-4b) da Boson AI.*

</div>

---

> ⚠️ **Leia a seção [Uso Responsável e Consentimento](#-uso-responsável-e-consentimento) antes de começar.** O Higgs Studio 2 permite clonar uma voz humana a partir de poucos segundos de áudio. Esse recurso exige responsabilidade legal e ética: utilize apenas **a sua própria voz ou vozes com autorização explícita**.

---

## Sobre este fork (Higgs Studio 2)

O **Higgs Studio 2** é um fork do projeto original [`sjfischr/higgs-studio`](https://github.com/sjfischr/higgs-studio), reestruturado com uma interface web própria em **FastAPI + HTML/CSS/JS** inspirada no **Speech Studio**, mantendo 100% do processamento local na sua GPU sem nuvem, sem conta e sem limites de uso.

### Principais novidades e melhorias desta versão

- **Interface Web Editorial (estilo Speech Studio):** navegação lateral fixa (`Início`, `Vozes`, `Gerar`, `Lotes`, `Histórico`, `Configuração`) e **player de áudio fixo no rodapé** para ouvir prévias e resultados sem sair da tela.
- **Biblioteca de Vozes Clonadas (`Vozes`):** envie um áudio de referência uma única vez (WAV, MP3, M4A, OGG), adicione transcrição, idioma, descrição e tags, favorite ou arquive vozes e reutilize-as com um clique.
- **Tela `Gerar` aprimorada:**
  - Seleção direta de **voz salva** (ou clonagem rápida avulsa) e **idioma** (`pt-BR`, `en-US`, `es-ES`, `fr-FR`, `de-DE`, `it-IT`, `ja-JP`, `zh-CN`) com ajuste automático do perfil de amostragem.
  - **Inserção na posição do cursor** para efeitos sonoros (`<|sfx:...|>` ) e pausas (`<|prosody:pause|>`), além de seletores de emoção, estilo e prosódia.
  - **Efeitos de áudio pós-processados (via FFmpeg):** velocidade, tom (pitch em semitons), filtros de timbre (`warm`, `bright`, `radio`, `telephone`), eco/sala e normalização automática de volume.
- **Exportação em WAV ou MP3:** escolha baixar qualquer áudio gerado individualmente ou em lote no formato **WAV** ou **MP3**.
- **Lotes Multi-Personagem (`Lotes`):** cole um roteiro com marcadores (`[Lucia] fala...` ou `Lucia: fala...`) ou importe um arquivo `.txt`/`.csv`, revise linha a linha escolhendo a voz e emoção de cada personagem em uma tabela, acompanhe o progresso na GPU, regenere falas individuais e baixe **cada linha em um arquivo separado dentro de um `.zip`** (em WAV ou MP3) acompanhado de `roteiro_manifesto.txt`.
- **Histórico local (`Histórico`):** acervo pesquisável de todas as gerações individuais com reprodução instantânea e download em WAV ou MP3.

---

## Instalação e Início Rápido

```bash
git clone https://github.com/Hootek/higgs-studio2.git
cd higgs-studio2
pip install -r requirements.txt        # instale o PyTorch com suporte a CUDA em pytorch.org
python app.py
```

No Windows, após configurar o ambiente virtual `venv`, você também pode iniciar com um clique pelo arquivo **`Iniciar Higgs Studio.bat`**.

1. Ao abrir no navegador (`http://127.0.0.1:8000`), vá na aba **⚙ Configuração** → **⬇ Baixar todos os modelos** (~9,4 GB) e aguarde a conclusão.
2. Depois acesse **🎙 Vozes** para clonar e salvar suas vozes, **≋ Gerar** para falas individuais ou **▤ Lotes** para diálogos e produções com vários personagens.

> **Nota sobre o repositório do modelo:** o aplicativo baixa automaticamente a versão convertida para 🤗 Transformers [`multimodalart/higgs-audio-v3-tts-4b-transformers`](https://huggingface.co/multimodalart/higgs-audio-v3-tts-4b-transformers), que expõe `generate_speech()` diretamente. Os pesos originais `bosonai/higgs-tts-3-4b` são voltados para vLLM-Omni / SGLang-Omni e não acionam este app diretamente.

> **Nota sobre FFmpeg (opcional, recomendado):** para converter downloads em **MP3** e aplicar efeitos de pós-processamento (velocidade, pitch, filtros e eco), tenha o `ffmpeg` instalado e disponível no `PATH` do sistema. Sem ele, a geração e o download em **WAV** continuam funcionando normalmente.

---

## Requisitos de Hardware

| Componente | Recomendado |
|---|---|
| **GPU** | NVIDIA com ~12 GB+ de VRAM (roda com folga em tempo real em uma RTX 4090) |
| **Disco** | ~12 GB livres para os pesos dos modelos e áudios gerados |
| **Sistema** | Windows / Linux com PyTorch habilitado para CUDA |

---

## Tags de Expressão Nativas (Higgs Audio v3)

Os seletores e botões da interface inserem estas tags para você, mas você também pode digitá-las diretamente no texto usando a sintaxe `<|categoria:valor|>`:

- **Regras de posicionamento:** tags de entrega (`emotion`, `style`, `prosody` de frase) vão no **início** do texto; `<|prosody:pause|>` e `<|prosody:long_pause|>` vão exatamente onde a pausa deve ocorrer; e cada `<|sfx:...|>` deve ser seguido pela onomatopeia correspondente (ex.: `<|sfx:laughter|>Haha`).

<details>
<summary><b>Emoções</b> (21)</summary>

`elation` · `amusement` · `enthusiasm` · `determination` · `pride` · `contentment` · `affection` · `relief` · `contemplation` · `confusion` · `surprise` · `awe` · `longing` · `arousal` · `anger` · `fear` · `disgust` · `bitterness` · `sadness` · `shame` · `helplessness`

</details>

<details>
<summary><b>Estilos</b> (3)</summary>

`singing` · `shouting` · `whispering`

</details>

<details>
<summary><b>Efeitos Sonoros</b> (9) — usar com onomatopeia logo após</summary>

| Token | Exemplo logo após |
|---|---|
| `sfx:cough` | Ahem / Cof |
| `sfx:laughter` | Haha / Hehe |
| `sfx:crying` | Buá / Snif |
| `sfx:screaming` | Ahh / Aaah |
| `sfx:burping` | Burp |
| `sfx:humming` | Hmm / Mmm |
| `sfx:sigh` | Ah / Ufa |
| `sfx:sniff` | Sniff |
| `sfx:sneeze` | Atchim |

</details>

<details>
<summary><b>Prosódia</b> (10)</summary>

`speed_very_slow` (≈0.65×) · `speed_slow` (≈0.85×) · `speed_fast` (≈1.2×) · `speed_very_fast` (≈1.4×) · `pitch_low` (≈−3 st) · `pitch_high` (≈+2.5 st) · `pause` (≈400–700 ms) · `long_pause` (≈700–1500 ms) · `expressive_high` · `expressive_low`

</details>

**Exemplo:**
```
<|emotion:amusement|><|prosody:expressive_high|>Nossa, isso ficou muito engraçado! <|sfx:laughter|>Haha, não esperava por essa.
```

---

## 🛡️ Uso Responsável e Consentimento

O Higgs Studio 2 sintetiza e clona vozes humanas. Utilize este software de forma ética e legal:

- ✅ Utilize **apenas a sua própria voz** ou vozes para as quais você possua **permissão explícita e documentada**.
- ❌ **Nunca** use para se passar por outra pessoa, aplicar golpes, gerar conteúdo difamatório, assédio, desinformação política ou clonar vozes de menores de idade.
- **Informe que o áudio foi gerado por IA** sempre que compartilhar o material, para não enganar ouvintes.

Este projeto não inclui marca d'água nem verificação de identidade — é uma ferramenta local de criação e pesquisa, e toda a responsabilidade pelo uso recai sobre quem o executa.

---

## Licença, Créditos e Atribuição

- **Fork Higgs Studio 2:** derivado do projeto original [`sjfischr/higgs-studio`](https://github.com/sjfischr/higgs-studio) (licença MIT).
- **Código do Higgs Studio / Higgs Studio 2:** [MIT](LICENSE) © seus contribuidores.
- **Modelo Higgs Audio v3:** regido pela **Boson Higgs TTS 3 Research and Non-Commercial License** — uso pessoal, não comercial e auto-hospedado. Para uso comercial, consulte a [Boson AI](https://www.boson.ai/).
- **App original de referência:** adaptado de [`multimodalart/higgs-audio-v3-tts`](https://huggingface.co/spaces/multimodalart/higgs-audio-v3-tts).
- **Moonshine ASR:** [`UsefulSensors/moonshine-base`](https://huggingface.co/UsefulSensors/moonshine-base), usado na transcrição automática de clipes de referência.

---

<div align="center">
<sub>Higgs Studio 2 é um fork independente e não comercial. Não é afiliado nem endossado pela Boson AI.</sub>
</div>
