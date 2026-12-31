---
title: Sign in to a server node
description: Sign in a server node with a code, in its window or in a terminal, without a password on the machine; the messages, the CyxWiz server, and how long a sign-in lasts.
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
network. You do it once, with a code that you enter on the website. The node
signs itself in; its window and its commands only show what it says, so both do
the same.

## Sign in in the window

While the node is signed out, `cyxwiz-server-gui` shows the sign-in and nothing
else.

1. Check the line under the button: it names the server the node signs in at,
   and says whether that answers. **Change** chooses
   [another one](#change-the-cyxwiz-server).
2. Click **Sign in**. The website opens, and the window shows a code and how long
   it is valid.
3. Sign in to the website if it asks you to, enter the code and click
   **Continue**. You can also open the address on your phone.
4. The page shows the machine that asks: its name, system, processor, graphics
   cards and address. Click **Allow** if it is yours. A few seconds later the
   window shows the node; when it lends nothing yet, click **Choose what you
   lend**.

**Copy the code** puts it on the clipboard. **Cancel** ends the waiting, and the
code signs nobody in after that. So does closing the window.

**Use email and password instead** shows two fields, for a CyxWiz service without
codes or a website you cannot reach. The password goes to the node on this
machine and from there to the service; it is not kept, and it is wiped when the
sign-in is over. A window that shows a node on another machine has no such
fields, because the way there is not encrypted: use the code.
**Create an account** and **Forgot password** open the pages of the current
service's website.

## Sign in with a code

In a terminal, over SSH or on a machine without a screen, with the daemon
running:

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
| Not signed in | You pressed Ctrl+C, or closed the window. The code signs nobody in after that | Run the command again |
| This node works for an account already | It is signed in and lends its devices | To move it to another account, `cyxwiz-node sign-out` first |
| Too many codes were asked for | The service limits them for each network address | Wait as long as it says |
| This CyxWiz service has no codes to sign in with | The service is older, or has no website | The command goes on and asks for your email and password; the window shows its fields for them |

A service that does not answer for a moment does not end the waiting: the node
asks again until the code has run out. The node does the asking. The command
only shows the code, so nothing secret passes through it, and you can also run
it from another machine with `--node`; the page shows which machine you allow.

`cyxwiz-node sign-in --password` asks for your email and password instead, only
on the node's own machine, and answers with the [messages below](#messages).
The window shows the same messages; click **Sign in** again where the table says
to run the command again.

## Messages

After an email and a password. In the window a message stands above the button
and stays while you type, until the next try. The service's raw reply never
shows; the node's log has it.

| Message | What happened | What to do |
| --- | --- | --- |
| Can't reach the CyxWiz service at `host:port` | No connection, or a timeout | Try again, or change the server |
| That password doesn't match this email | The service refused the password | Try again, or reset it on the website |
| No account with that email | The service knows no such user | Check the spelling, or create an account |
| The CyxWiz service had a problem | The service failed (HTTP 5xx) | Try again in a moment |
| This account is suspended / Too many sign-in attempts | The service said so | Contact support, or wait a minute |
| This node is registered to another account | The node works for one account, and another one signed in | [Sign it out](#sign-out) first, or sign in with the account it has |

A node that lost its sign-in says why in the same place. See
[How long a sign-in lasts](#how-long-a-sign-in-lasts).

## Change the CyxWiz server

One address decides where the node signs in and which central server it
reports to. **Change**, on the sign-in, opens the **CyxWiz server** dialog. It
has the address, four examples you can click (**This PC**
`http://localhost:8000`, **Another PC**, **No front door**, **CyxWiz**), what
kind of address it is, and a row each for central and sign-in saying whether it
answers (asked about half a second after you stop typing, and again every half
minute). An address that cannot be used is refused with the reason. For an
`https://` server whose certificate comes from a private CA, choose that under
**Certificate authority (optional)**; the rows then say whether the server
answers with it.

**Use this server** has the node save both, as `network.cyxwiz_server` and
`network.server_ca_file`, in its settings file and start again with them, which
takes some seconds. While the node cannot say its settings, the button stays off and
the dialog says why. The dialog is not offered while somebody uses the machine,
because a restart would end their job. **Settings > CyxWiz server** changes the same
address of a node that is signed in, and asks before it signs out.

A node that was started with `--server=` or `--central-server=` has no **Change**:
the option decides its server, and the sign-in says so. Start the node without it to
choose the server in the window.

## Your machines on the website

**Devices** in your account on the website lists every machine whose node you
signed in. The node keeps its entry right by itself, also without its window:

| On the page | What it says |
| --- | --- |
| Name and ID | The name from **Settings** (`node.name`), or the computer's own, and the ID the central server knows it by |
| Online or offline | Whether others can reserve it now. A node that its owner took offline, whose card is [busy with its owner's own work](run-a-server-node.md#when-you-use-the-machine-yourself), that checks its devices, trains in a group or lends nothing shows as offline, and so does one that was not heard of for a minute |
| What it has | The system, the memory, and how many graphics cards and processors |
| What it lends | Each device you lend, with how much of its memory or its threads |
| Version, last seen | The node's version, and when it was last heard of |

**Remove Machine**, in the entry's menu, takes the machine off your account and
signs its node out: within a minute when it runs, else when it starts. The node
leaves the network, and says "This machine was removed from its account". To use
the machine again, sign in on it: it goes online with what it lent before.

If somebody else has the machine now, because you gave it away, lost it or it was
stolen, change your password too: the browser on it may be signed in.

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
restart it or choose again. A removed machine notices within a minute;
a changed password at the next renewal, within 12 hours.

A sign-in service that does not answer is no reason to sign out. The node goes
on with the sign-in it has, which counts for 24 hours, and is renewed when half
of that has passed. When it runs out before the service answers, the node is
"No connection", says so, and goes back online by itself.

A node that works for one account stays with it: when somebody else signs in,
the answer is "This node is registered to another account". Sign it out first,
then sign in with the other. A node that the central server refused leaves its
old account when another one signs in: **Use another account**, on the
**Overview** page, does that. For the central server the machine is then a new
node, of the new account, and it is not lent until you choose what you lend.

## Sign out

**Settings > Sign out**, or `cyxwiz-node sign-out`: the node leaves the
network, also when somebody has it reserved
([which lowers its reputation score](run-a-server-node.md#leaving-a-reservation-early)), forgets the sign-in, and takes the machine off your account's
**Devices** page. When the sign-in service does not answer at that moment, the
node does the last part later by itself, also after a restart at the same server.
After a change of the server it cannot: remove the machine on the old server's
website then. What you chose to lend stays chosen for the next sign-in.
Sign out while the node runs: a node that is stopped keeps its sign-in, and goes
online with it at the next start. To sign out a machine you cannot reach, remove
it on the website.

A job that trains on the machine goes on when you sign out or remove the
machine, but the node can no longer tell the central server how it ended. Let
it finish first, if you can.

## Where it is kept

- The node's sign-in and the machine's key: `node.json` in the node's folder,
  `%APPDATA%\CyxWiz\server-node` on Windows. The window keeps no sign-in and no
  password. An earlier window kept a sign-in of its own in `auth.json` beside it;
  nothing reads that file any more, so delete it.
  See [Where else the node keeps things](settings.md#where-else-the-node-keeps-things).
  Only you can read the file; who has it can act for your account as this
  machine. Removing the machine on the website ends both. The central server and
  CyxCloud can still take the last sign-in for up to 24 hours, until it runs out.
  The file also says which central server and accounts service the two are for: a
  node that starts with another one forgets them and waits for a new sign-in.
- The sign-in service address: `network.cyxwiz_server`, else
  `network.auth_api_url`, in the node config. See
  [Server node settings](settings.md).
