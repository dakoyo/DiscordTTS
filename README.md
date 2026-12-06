# DiscordTTS

拡張性を重視した Discord 用音声読み上げ Bot です。初期エンジンとして非公式の Microsoft Edge TTS（`edge-tts`）を搭載しており、共通の `TTSEngine` インターフェースを実装することで、将来的に VOICEVOX・OpenAI TTS・ElevenLabs・Google Cloud TTS など任意の読み上げ API を追加できます。

## 主な機能

- **スラッシュコマンドによる操作** (`/join`, `/leave`, `/skip`, `/clear`, `/voice`, `/voices`, `/settings`, `/dict`, `/autojoin`)
- **日本語音声対応（最大 32 種類）**: Edge TTS（2 種）に加え、AquesTalk10（ゆっくり系 7 種）、Google Cloud TTS（15 種）、Gemini TTS（8 種）を `[Edge] ななみ`, `[AqTk] 女声1`, `[GCP] あかり`, `[Gemini] そら` のようなエンジン略称付きの日本語名で選択可能。裏側のエンジンは選択した音声に応じて自動切替
- **無料枠上限ガード & 自動フォールバック**: Google Cloud TTS の月間無料枠 80% 上限（`GOOGLE_TTS_QUOTA_RATIO`）や Gemini TTS 無料枠のレート制限（`429`）到達時は、自動で Edge TTS へフォールバックして読み上げを継続
- **順次キュー再生**: メッセージを順番に合成して途切れず再生（1 サーバー最大 50 件、エラー時も次の読み上げへ継続）
- **テキスト整形**: URL・コードブロック・ネタバレの省略、カスタム絵文字の除去、文字数制限（`以下略`）、`;` プレフィックスによる読み上げスキップ
- **サーバー／個人別の設定永続化 (SQLite)**:
  - サーバーごとのデフォルト音声・速度・高さ・音量・名前読み上げ・入退出通知・最大文字数
  - ユーザーごとの音声・速度・高さの上書き設定
  - サーバー固有の単語読み上げ辞書 (`/dict`)
  - 自動参加するボイスチャンネルと読み上げ対象テキストチャンネルの紐付け (`/autojoin`)
- **自動参加・自動退出**: 設定したボイスチャンネルに誰かが参加すると自動で接続し、誰もいなくなると自動で切断し通知

## アーキテクチャ

```text
src/discord_tts/
├── __main__.py          # CLI エントリーポイント
├── config.py            # 環境変数設定 (AppConfig)
├── bot.py               # TTSBot, Intents, Opus ロード
├── audio/
│   └── player.py        # サーバーごとの再生キュー (GuildAudioSession) と接続管理 (VoiceManager)
├── cogs/
│   └── tts_cog.py       # スラッシュコマンドとメッセージ/VCイベント処理
├── storage/
│   └── sqlite.py        # SQLite 永続化と設定解決
└── tts/
    ├── base.py          # TTSEngine 抽象基底クラス・データ型
    ├── registry.py      # エンジン登録・取得 (TTSRegistry)
    ├── sanitizer.py     # 読み上げ前テキスト整形
    └── engines/
        ├── aquestalk.py     # AquesTalk10 ローカルエンジン実装（AqKanji2Koe / pyopenjtalk 対応）
        ├── edge.py          # Edge TTS エンジン実装
        ├── gemini.py        # Gemini TTS エンジン実装（429 自動クールダウン付き）
        └── google_cloud.py  # Google Cloud TTS エンジン実装（月間上限ガード付き）
```

## 必要環境

- Python 3.11 以上（`.python-version` は `3.13`）
- [uv](https://docs.astral.sh/uv/)
- `ffmpeg`（音声デコード／PCM 変換用）
- `libopus`（Discord ボイス送信に必要。macOS Homebrew の場合は `/opt/homebrew/lib/libopus.dylib` を自動検出します）

## Discord Bot の準備

1. [Discord Developer Portal](https://discord.com/developers/applications) でアプリケーションと Bot を作成します。
2. **Bot** タブで **Message Content Intent** を有効にします（テキストチャンネルのメッセージ読み上げに必須）。
3. OAuth2 URL Generator でスコープ `bot` と `applications.commands` を選択し、以下の権限を付与してサーバーに招待します。
   - View Channels / Read Messages
   - Send Messages
   - Connect / Speak

## セットアップ & 起動

```bash
# 依存パッケージをインストール
uv sync

# 環境変数ファイルを準備し、DISCORD_TOKEN を設定
cp .env.example .env

# Bot を起動
uv run discord-tts
```

> **開発時のヒント**: `.env` に `DISCORD_GUILD_ID` を設定すると、グローバル同期の反映待ち（最大 1 時間）なしにそのサーバーへ即座にスラッシュコマンドが同期されます。
>
> **Google Cloud TTS を有効にする**: `.env` に `GOOGLE_TTS_API_KEY` を設定すると 15 種類の日本語音声が自動的に追加されます。`GOOGLE_TTS_QUOTA_RATIO`（既定 `0.8` = 無料枠の 80%）を超えたモデル帯は自動で Edge TTS へフォールバックします。
>
> **Gemini TTS を有効にする（無料枠）**: `.env` に Google AI Studio の `GEMINI_API_KEY` を設定するとプリビルド音声 8 種類が追加されます（`GEMINI_TTS_MODEL` は既定 `gemini-3.8-flash-lite-tts`、`gemini-3.8-flash-tts` も指定可）。無料枠の `429` レート制限時は自動でクールダウンに入り、その間 Edge TTS へフォールバックします。
>
> **AquesTalk10 を有効にする（ゆっくりボイス 7 種）**:
> 1. 株式会社アクエストのサイトから `AquesTalk10 Mac`（または Linux 版）の SDK を取得し、`vendor/aquestalk/` 配下に配置します（※ライセンス上、SDK バイナリを Git リポジトリへコミット・再配布しないでください）。
> 2. `.env` に `AQUESTALK_LIB_PATH=vendor/aquestalk/AquesTalk.framework/AquesTalk`（製品版の場合は `AQUESTALK_DEV_KEY` / `AQUESTALK_USR_KEY` も設定）を指定すると `[AqTk] 女声1` 〜 `[AqTk] ロボット2` の 7 種類が追加されます。
> 3. 漢字→読み変換は `AQUESTALK_KANJI2KOE_PATH` と `AQUESTALK_DIC_DIR` を設定すれば公式の `AqKanji2Koe` を使用し、未設定時は自動で無料の `pyopenjtalk`（`pyopenjtalk-plus`）にフォールバックします。

## コマンド一覧

| コマンド | 説明 |
| --- | --- |
| `/join` | 実行者が参加しているボイスチャンネルに接続し、実行チャンネルを読み上げ対象に設定 |
| `/leave` | ボイスチャンネルから切断し、キューをクリア |
| `/skip` | 現在再生中の読み上げをスキップ |
| `/clear` | キュー内の待機メッセージを削除して再生を停止 |
| `/voice` | 個人用の音声（`[Edge] ななみ`, `[GCP] あかり`, `[Gemini] そら` 等）・速度・高さを設定・確認・リセット |
| `/voices` | 利用可能な日本語の読み上げ音声一覧を表示 |
| `/settings show` | サーバーのデフォルト設定を表示 |
| `/settings set` | サーバーのデフォルト設定を変更（音声・速度・高さ・音量・名前読み上げ・入退出・最大文字数） |
| `/settings reset` | サーバー設定を初期値へリセット |
| `/dict add` | 読み上げ辞書に単語と読み方を登録 |
| `/dict remove` | 読み上げ辞書から単語を削除 |
| `/dict list` | 読み上げ辞書の一覧を表示 |
| `/autojoin add` | 自動参加するボイスチャンネルと読み上げ対象テキストチャンネルを設定 |
| `/autojoin remove` | 指定したボイスチャンネルの自動参加設定を解除 |
| `/autojoin list` | 自動参加設定の一覧を表示 |
| `/autojoin clear` | サーバー内の自動参加設定をすべて削除 |

## 新しい TTS エンジン／API を追加する方法

1. `src/discord_tts/tts/engines/` に新しいモジュールを作成し、`TTSEngine`（[base.py](file:///Users/dakoyo/src/github.com/dakoyo/DiscordTTS/src/discord_tts/tts/base.py)）を継承したクラスを実装します。
   - `engine_id`: 内部用のエンジン識別子（例: `"voicevox"`, `"openai"`）。ユーザー側の UI には表示されません
   - `display_name`: 内部管理・ログ用の名称
   - `default_voice_id`: デフォルトの話者 ID
   - `synthesize(request: SynthesisRequest) -> SynthesisResult`: 音声バイト列とフォーマット（`"mp3"`, `"wav"` など）を返す非同期メソッド
   - `list_voices(language: str | None = None) -> list[VoiceInfo]`: 利用可能な話者一覧（日本語名と性別）を返す非同期メソッド
2. `src/discord_tts/tts/registry.py` の `create_default_registry` で `registry.register(MyNewEngine(...))` を呼び出して登録します。
3. 登録すると自動的に `/voices`・`/voice`・`/settings set` の音声選択肢へ統合され、ユーザーがその音声を選ぶと裏側の担当エンジンも自動で切り替わります。

## テスト・Lint

```bash
uv run pytest -v
uv run ruff check src tests
```
