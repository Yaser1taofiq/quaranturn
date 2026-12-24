# Security

Please report vulnerabilities [privately](https://github.com/Yaser1taofiq/quaranturn/security/advisories/new), not in a public issue.

What the proxy is meant to guarantee:

- It only connects to the configured model server, through `HTTPS_PROXY` if you have set that and the server is on another machine. There is no telemetry and no update check.
- It listens on `127.0.0.1` and refuses to listen on other addresses without a token, unless told otherwise.
- Websites in your browser cannot use it, neither with requests to `localhost` nor with DNS rebinding, unless you list them in `allowed_origins`.
- Your token never reaches the model server, and neither the token nor the API key is ever printed or logged.
- Session data is stored in your user directory, in a file that only you can read (on Windows, with the permissions of that directory). It contains single statements and numbers from your conversations, but not the conversations.
- A tool cannot put words into the assistant's mouth. When a statement is corrected with a tool result, only numbers, dates and the like are taken from it, and product names from a fixed list.

What it does not do: it is no protection against prompt injection. Tool results reach the model as they are, and the content of a file that a tool reads counts as evidence. If your agent reads things that strangers can write, such as e-mails or tickets, add those tools to [`untrusted_tools`](docs/settings.md#tools). Web pages are already left out.
