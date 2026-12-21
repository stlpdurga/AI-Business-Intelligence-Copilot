import { createClient } from "@supabase/supabase-js";
import { Streamlit } from "streamlit-component-lib";
import "./style.css";

const root = document.getElementById("root");
let client = null;
let clientKey = null;
let subscription = null;
let latestMode = "login";
let loginInProgress = false;
let handledCodes = new Set();
let callbackError = null;

const providers = [
  { id: "google", label: "Continue with Google" },
  { id: "azure", label: "Continue with Microsoft" },
  { id: "github", label: "Continue with GitHub" },
];

function showMessage(message, isError = false) {
  const node = root.querySelector("[data-message]");
  if (!node) return;
  node.textContent = message || "";
  node.classList.toggle("error", Boolean(isError));
}

function publishSession(session, signedOut = false) {
  if (session?.access_token) {
    Streamlit.setComponentValue({
      access_token: session.access_token,
    });
  } else if (signedOut) {
    Streamlit.setComponentValue({ signed_out: true });
  }
}

function ensureClient(args) {
  const nextKey = `${args.supabase_url}:${args.anon_key}`;
  if (client && clientKey === nextKey) return client;
  if (subscription) subscription.unsubscribe();
  client = createClient(args.supabase_url, args.anon_key, {
    auth: {
      autoRefreshToken: true,
      detectSessionInUrl: false,
      flowType: "pkce",
      persistSession: true,
    },
  });
  clientKey = nextKey;
  const listener = client.auth.onAuthStateChange((_event, session) => {
    publishSession(session, !session);
  });
  subscription = listener.data.subscription;
  client.auth.getSession().then(({ data, error }) => {
    if (error) showMessage("Could not restore the sign-in session. Please try again.", true);
    publishSession(data?.session, !data?.session);
  });
  return client;
}

async function exchangeCallbackCode(args) {
  const code = args.oauth_code;
  if (!code || handledCodes.has(code)) return;
  handledCodes.add(code);
  try {
    const { data, error } = await client.auth.exchangeCodeForSession(code);
    if (error) throw error;
    publishSession(data.session);
    showMessage("Sign-in complete. You can return to the BizInsight tab.");
  } catch (error) {
    callbackError = "Sign-in could not be completed. Check the OAuth redirect configuration and retry.";
    showMessage(callbackError, true);
  }
}

async function beginSignIn(provider, redirectTo, button) {
  if (loginInProgress) return;
  loginInProgress = true;
  button.disabled = true;
  showMessage("Connecting to your identity provider...");
  const popup = window.open(
    "about:blank",
    "bizinsight_oauth",
    "popup=yes,width=560,height=720,resizable=yes,scrollbars=yes",
  );
  try {
    const options = {
      redirectTo,
      skipBrowserRedirect: true,
    };
    if (provider === "azure") options.scopes = "email";
    const { data, error } = await client.auth.signInWithOAuth({
      provider,
      options,
    });
    if (error) throw error;
    if (!data?.url) throw new Error("OAuth did not return a sign-in URL.");
    if (popup) {
      popup.location.replace(data.url);
      showMessage("Finish sign-in in the pop-up window. This page will update automatically.");
    } else {
      showMessage("The sign-in pop-up was blocked. Allow pop-ups for BizInsight and try again.", true);
    }
  } catch (error) {
    if (popup && !popup.closed) popup.close();
    showMessage(
      "Sign-in could not be started. Check the Supabase project URL, public key, and provider settings.",
      true,
    );
  } finally {
    loginInProgress = false;
    button.disabled = false;
  }
}

async function signOut(button) {
  button.disabled = true;
  try {
    const { error } = await client.auth.signOut({ scope: "local" });
    if (error) throw error;
    publishSession(null, true);
    showMessage("You have been signed out.");
  } catch (error) {
    showMessage("Sign-out failed. Please retry.", true);
  } finally {
    button.disabled = false;
  }
}

function render(args) {
  latestMode = args.mode;
  root.innerHTML = `
    <section class="auth-panel" aria-label="BizInsight authentication">
      <div class="auth-buttons"></div>
      <p class="auth-message" data-message aria-live="polite"></p>
    </section>
  `;
  const buttons = root.querySelector(".auth-buttons");
  if (latestMode === "logout") {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "auth-button logout-button";
    button.textContent = "Sign out";
    button.addEventListener("click", () => signOut(button));
    buttons.append(button);
  } else {
    for (const provider of providers) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "auth-button";
      button.textContent = provider.label;
      button.addEventListener("click", () => beginSignIn(provider.id, args.redirect_to, button));
      buttons.append(button);
    }
    if (args.oauth_error) {
      showMessage("The identity provider rejected sign-in. Please try again.", true);
    } else if (callbackError) {
      showMessage(callbackError, true);
    } else if (args.oauth_code) {
      showMessage("Completing secure sign-in...");
    } else {
      showMessage("First-time sign-in creates your BizInsight account.");
    }
  }
  Streamlit.setFrameHeight();
  exchangeCallbackCode(args);
}

Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, (event) => {
  const args = event.detail.args;
  ensureClient(args);
  render(args);
});
Streamlit.setComponentReady();
