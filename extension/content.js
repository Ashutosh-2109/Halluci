chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === "extract") {
    let prompt = "";
    let response = "";

    try {
      // 1. ChatGPT Logic
      if (window.location.hostname.includes('chatgpt.com') || window.location.hostname.includes('openai.com')) {
        const conversations = document.querySelectorAll('[data-message-author-role]');
        if (conversations.length >= 1) {
          // Iterate backwards to find the last assistant message and the user prompt right before it
          for (let i = conversations.length - 1; i >= 0; i--) {
            const role = conversations[i].getAttribute('data-message-author-role');
            if (role === 'assistant' && !response) {
              response = conversations[i].innerText;
            } else if (role === 'user' && !prompt && response) {
              prompt = conversations[i].innerText;
              break;
            }
          }
        }
      } 
      // 2. Claude Logic
      else if (window.location.hostname.includes('claude.ai')) {
         const msgs = document.querySelectorAll('.font-user-message, .font-claude-message');
         if (msgs.length >= 1) {
             for (let i = msgs.length - 1; i >= 0; i--) {
                 if (msgs[i].classList.contains('font-claude-message') && !response) {
                     response = msgs[i].innerText;
                 } else if (msgs[i].classList.contains('font-user-message') && !prompt && response) {
                     prompt = msgs[i].innerText;
                     break;
                 }
             }
         }
      }
      
      // 3. Generic Fallback
      if (!response) {
         const mdBlocks = document.querySelectorAll('.markdown, .prose');
         if (mdBlocks.length > 0) {
             response = mdBlocks[mdBlocks.length - 1].innerText;
         } else {
             const p = document.querySelectorAll('p');
             if (p.length > 0) {
                 response = p[p.length - 1].innerText;
             } else {
                 response = document.body.innerText.substring(0, 500); // Last resort
             }
         }
      }
      
      sendResponse({ prompt, response });
    } catch(e) {
      console.error("Halluci Extension Error:", e);
      sendResponse({ prompt: "", response: "" });
    }
  }
  return true; // keeps the message channel open
});
