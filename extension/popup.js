document.getElementById('analyzeBtn').addEventListener('click', async () => {
  const btn = document.getElementById('analyzeBtn');
  const btnText = document.getElementById('btnText');
  const btnSpinner = document.getElementById('btnSpinner');
  const scoreContainer = document.getElementById('scoreContainer');
  const riskScore = document.getElementById('riskScore');
  const claimsList = document.getElementById('claimsList');

  // Loading state
  btn.disabled = true;
  btnText.style.display = 'none';
  btnSpinner.style.display = 'block';
  claimsList.innerHTML = '';
  scoreContainer.style.display = 'none';

  try {
    let [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    
    // Send message to extract text
    const response = await new Promise((resolve) => {
      chrome.tabs.sendMessage(tab.id, { action: "extract" }, resolve);
    });

    if (!response || (!response.prompt && !response.response)) {
      throw new Error('Could not find AI response on this page. Please open a chat on ChatGPT or Claude.');
    }
    
    // Call FastAPI backend
    const apiRes = await fetch('http://localhost:8000/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: response.prompt || "", response: response.response || "" })
    });
    
    if (!apiRes.ok) throw new Error('Backend API error. Ensure FastAPI is running on port 8000.');
    
    const data = await apiRes.json();
    
    // Update Score
    const scoreVal = (data.score * 100).toFixed(0);
    riskScore.textContent = `${scoreVal}%`;
    riskScore.style.color = scoreVal < 30 ? 'var(--success)' : (scoreVal < 60 ? 'var(--warning)' : 'var(--danger)');
    scoreContainer.style.display = 'block';
    
    // Render Claims
    data.claims.forEach((c, index) => {
      const card = document.createElement('div');
      card.className = `claim-card ${c.status}`;
      card.style.animationDelay = `${index * 0.1}s`; // staggered animation
      
      let evidenceHtml = '';
      if (c.evidence && c.evidence.length > 0 && c.evidence[0] !== "No evidence found.") {
        evidenceHtml = `<div class="evidence">🔍 ${c.evidence[0]}</div>`;
      }

      card.innerHTML = `
        <div class="claim-text">"${c.text}"</div>
        <div class="claim-meta">
          <span class="status-badge ${c.status.replace(/ /g, '-')}">${c.status}</span>
          <span>Conf: ${(c.confidence * 100).toFixed(0)}%</span>
        </div>
        ${evidenceHtml}
      `;
      claimsList.appendChild(card);
    });
    
  } catch (err) {
    claimsList.innerHTML = `<div style="color: var(--danger); text-align: center; padding: 20px; background: rgba(239, 68, 68, 0.1); border-radius: 12px; font-weight: 500;">${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btnText.style.display = 'block';
    btnSpinner.style.display = 'none';
  }
});
