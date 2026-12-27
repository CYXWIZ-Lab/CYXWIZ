---
title: Sign in to a server node
description: Sign in a server node with a code, without a password on the machine, or on the GUI's sign-in card; its messages, the CyxWiz server, and how long a sign-in lasts.
type: reference
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-27
related:
  - run-a-server-node.md
  - settings.md
  - ../server-address.md
redirect_from:
  - cyxwiz-server-node/docs/usage/sign-in.md
---

Signing in links the machine to your CyxWiz account so it can be lent to the
network. In a terminal you do it with a code; the server node GUI opens on a
sign-in card.

## Sign in with a code

No password is typed on the machine, so this suits one that you reach over SSH,
or that has no screen. With the daemon running:

```bash
./cyxwiz-node sign-in
```

```text
Open  https://cloud.example.com/activate
Code  BCDF-GHJK

Waiting for you to allow this machine (10 minutes)...
```

1. Open the address on any device, your phone for example. Sign in to the
   website if it asks you to.
2. Enter the code and click **Continue**. The page shows the machine that asks:
   its name, system, processor, graphics cards and address.
3. Click **Allow** if it is yours. Within a few seconds the command says who
   signed in, and what the node does now:

   ```text
   Signed in as you@example.com.
   ```

Allow a machine only when you started its sign-in yourself. It acts for your
account until you remove it from **Devices**.

| Message | What happened | What to do |
| --- | --- | --- |
| This machine was refused on the website | Somebody clicked **Refuse** | Run the command again, if it was a mistake |
| The code ran out | Nobody answered in time | Run the command again for a new code |
| This one counts no more | Somebody ran `sign-in` again on this node, or signed it in or out in another way | Use the newer code, or look at `cyxwiz-node status` |
| Not signed in | You pressed Ctrl+C. The code signs nobody in after that | Run the command again |
| This node works for an account already | It is signed in and lends its devices | To move it to another account, `cyxwiz-node sign-out` first |
| Too many codes were asked for | The service limits them for each network address | Wait as long as it says |
| This CyxWiz service has no codes to sign in with | The service is older, or has no website | The command goes on and asks for your email and password |

A service that does not answer for a moment does not end the waiting: the node
asks again until the code has run out. The node does the asking. The command
only shows the code, so nothing secret passes through it, and you can also run
it from another machine with `--node`; the page shows which machine you allow.

`cyxwiz-node sign-in --password` asks for your email and password instead, only
on the node's own machine, and answers with the
[messages of the card](#messages).

## The card

- **Signing in to `host:port` · Change**: the CyxWiz service this node signs
  in with. It comes from the node config: `network.cyxwiz_server` (the
  [server address](../server-address.md)) when set, else
  `network.auth_api_url` (default `http://127.0.0.1:3002/api`). **Change**
  opens the **CyxWiz server** dialog (below).
- **Email** and **Password**. The email is remembered between runs; the
  password never is, and it is wiped from memory as soon as the request is
  sent. Enter submits from either field; the eye button shows the password.
- **Sign in** stays off until both fields have text. While the request runs
  the fields lock and the button reads "Signing in…".
- **Create an account** opens the registration page of the current service's
  website.
- **Work offline** asks you to confirm what it means: local training only,
  nothing is lent, no one can reserve the machine, and it does not appear in
  the node list. Sign in later from **Account** to go online.
- The line under the card names the daemon version and whether the daemon is
  connected.

The cursor starts in the empty field: email on a first run, password when
the email was remembered.

## Messages

One message shows at a time, above the fields. It clears when you edit a
field or press Esc. The service's raw reply never shows; the node's log has
it.

| Message | What happened | What to do |
| --- | --- | --- |
| Can't reach the CyxWiz service at `host:port` | No connection, or a timeout | Try again, or **Change** the server |
| That password doesn't match this email | The service refused the password | Try again, or reset it on the website; a "Caps Lock is on" hint shows when it is |
| No account with that email | The service knows no such user | Check the spelling, or create an account (link in the message) |
| Your sign-in expired | The GUI's saved session was no longer accepted when it opened | Sign in again; the node and its jobs are not affected |
| This node is signed out | The node itself lost its sign-in, with the reason. See [How long a sign-in lasts](#how-long-a-sign-in-lasts) | Sign in again |
| The CyxWiz service had a problem | The service failed (HTTP 5xx) | Try again in a moment |
| This account is suspended / Too many sign-in attempts | The service said so | Contact support, or wait a minute |

## Change the CyxWiz server

One address decides where the node signs in and which central server it
reports to. The **CyxWiz server** dialog shows the address, four examples you
can click (**This PC** `http://localhost:8000`, **Another PC**, **No front
door**, **CyxWiz**), what kind of address it is, and a row each for central
and sign-in saying whether it answers (asked about half a second after you
stop typing). An address that cannot be used is refused with the reason.

**Use this server** saves it as `network.cyxwiz_server` in the config file
the node loaded, so the daemon reports to, and renews the sign-in at, the
same server after it restarts. **Settings > Network** edits the same address.

## After you sign in

A card shows the steps: **Signed in** (your email; the session is renewed in
the background), **Registering this machine** (the node puts it on your
account's list), **Choose what to lend**. Once your account lists the machine
the card closes after a few seconds and, when the node lends nothing yet, the
**Allocation** page opens so you can pick devices, memory and cores and press
**Apply** to go live.

If registering fails, the card says why ("The CyxWiz service didn't accept
it: …", "couldn't be reached", or that the server node doesn't answer) with
**Continue to the dashboard**. You stay signed in; the node tries again every
half minute while it runs.

## Your machines on the website

**Devices** in your account on the website lists every machine whose node you
signed in. The node keeps its entry right by itself, also without the GUI:

| On the page | What it says |
| --- | --- |
| Name and ID | The name from **Settings** (`node.name`), or the computer's own, and the ID the central server knows it by |
| Online or offline | Whether others can reserve it now. A node that is paused, checks its devices, trains in a group or lends nothing shows as offline, and so does one that was not heard of for a minute |
| What it has | The system, the memory, and how many graphics cards and processors |
| What it lends | Each device you lend, with how much of its memory or its threads |
| Version, last seen | The node's version, and when it was last heard of |

**Remove Machine**, in the entry's menu, takes the machine off your account and
signs its node out: within a minute when it runs, else when it starts. The node
leaves the network, and says "This machine was removed from its account". To use
the machine again, sign in on it: it goes online with what it lent before.

If somebody else has the machine now, because you gave it away, lost it or it was
stolen, change your password too. Removing it ends the node's sign-in, but the
GUI on it has one of its own.

## How long a sign-in lasts

You sign in on a machine once. With its entry in your account the node gets a
key of its own, and renews its sign-in with it: a node can run for months, and
one that was off for weeks goes online by itself when it starts. It stays
signed in until

- you sign it out,
- you remove the machine on the website,
- you change your account's password, or
- the account is suspended.

After the last three the sign-in service refuses the node. The node then leaves
the network and is signed out; its state says why, also after a restart. Sign
in again and it is back online at once with what it lent. You do not need to
restart it or press **Apply** again. A removed machine notices within a minute;
a changed password at the next renewal, within 12 hours.

A sign-in service that does not answer is no reason to sign out. The node goes
on with the sign-in it has, which counts for 24 hours, and is renewed when half
of that has passed. When it runs out before the service answers, the node is
"Offline", says so, and goes back online by itself.

The GUI hands your sign-in to the daemon when you sign in, and again when you
press **Apply**. It keeps a session of its own, which it does not renew by
itself: opened more than 24 hours after you signed in, it asks for your password
again. The node goes on meanwhile.

A node that works for one account stays with it when somebody else signs in
to the GUI. A node that waits for a sign-in, or that the central server
refused, leaves its old account when another one signs in, and is not lent
until that person presses **Apply**. While the node works for the first account,
**Apply** under another one ends with "This node is registered to another
account": sign out with the first one, then sign in with the other. For the
central server the machine is then a new node, of the new account.

## Sign out

**Account > Sign Out** signs out both the GUI and the node: the node leaves the
network, forgets the sign-in, and takes the machine off your account's
**Devices** page. When the sign-in service does not answer at that moment, the
node does the last part later by itself, also after a restart. What you chose
to lend stays chosen, and counts again when you sign in and press **Apply**.
Sign out while the node runs: a node that is stopped keeps its sign-in, and goes
online with it at the next start. To sign out a machine you cannot reach, remove
it on the website.

A job that trains on the machine goes on when you sign out or remove the
machine, but the node can no longer tell the central server how it ended. Let
it finish first, if you can.

## Where it is kept

- The GUI's session (sign-in, remembered email):
  `%APPDATA%\CyxWiz\server-node\auth.json` on Windows. This is a sign-in to your
  account like any other: only a new password ends one that somebody copied.
- The node's own sign-in and the machine's key: `node.json` in the same folder.
  See [Where else the node keeps things](settings.md#where-else-the-node-keeps-things).
  Only you can read the file; who has it can act for your account as this
  machine. Removing the machine on the website ends both. The central server and
  CyxCloud can still take the last sign-in for up to 24 hours, until it runs out.
- The sign-in service address: `network.cyxwiz_server`, else
  `network.auth_api_url`, in the node config. See
  [Server node settings](settings.md).
