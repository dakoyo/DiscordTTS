# DiscordTTS

Edge TTS / VOICEVOX / Gemini / Google Cloud に対応した Discord 用読み上げ Bot です。URL 要約やユーザーごとの音声設定にも対応しています。

## 導入方法

Discord Developer Portal で Bot の **Message Content Intent** を有効化し、音声・メッセージ権限を付けてサーバーへ招待します。`.env.example` を `.env` にコピーして `DISCORD_TOKEN`（必要に応じて `GEMINI_API_KEY`・`GOOGLE_TTS_API_KEY`・`GROQ_API_KEY` など）を設定したら、`docker compose up -d --build` で起動できます（設定や辞書は `./data` に永続化されます）。

## 使い方

VC に参加した状態で `/join` を実行するとそのテキストチャンネルの読み上げが始まり、`/leave` で切断します（`/autojoin` で自動参加・自動退出も設定できます）。個人ごとの声・速度・高さは `/voice` や入室メッセージのボタンから変更でき、`/settings` や `/dict` でサーバー設定や読み上げ辞書を管理できます。リプライ時は「リプライ、」付きで読み上げられ、読み上げ中リアクションのクリックやメッセージ削除で中断できます。
