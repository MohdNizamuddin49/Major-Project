document.getElementById('placementForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    const form = e.target;
    const btn = document.getElementById('submitBtn');
    const errorMsg = document.getElementById('errorMsg');
    
    // UI states
    const initialMsg = document.querySelector('.initial-msg');
    const loadingState = document.getElementById('loadingState');
    const predictionResults = document.getElementById('predictionResults');
    
    // UI elements
    const statusTitle = document.getElementById('statusTitle');
    const probFill = document.getElementById('probFill');
    const probValue = document.getElementById('probValue');
    const salaryContainer = document.getElementById('salaryContainer');
    const salaryValue = document.getElementById('salaryValue');
    
    const suggestionContainer = document.getElementById('suggestionContainer');
    const suggestionLabel = document.getElementById('suggestionLabel');
    const suggestionValue = document.getElementById('suggestionValue');

    // Reset UI
    errorMsg.textContent = '';
    initialMsg.classList.add('hidden');
    predictionResults.classList.add('hidden');
    loadingState.classList.remove('hidden');
    
    btn.disabled = true;
    probFill.style.width = '0%';
    suggestionContainer.style.display = 'none';

    // Gather data
    const formData = new FormData(form);
    const data = {};
    for (let [key, value] of formData.entries()) {
        // Automatically parse numeric values
        if (!isNaN(value) && value.trim() !== "") {
            data[key] = parseFloat(value);
        } else {
            data[key] = value;
        }
    }

    const processResult = (result) => {
        setTimeout(() => {
            loadingState.classList.add('hidden');
            predictionResults.classList.remove('hidden');

            // Format Placement Status
            if (result.placed === 1) {
                statusTitle.textContent = result.status_text || 'Placed!';
                statusTitle.className = 'status-title status-placed';
                
                if (result.suggestions) {
                    suggestionContainer.style.display = 'block';
                    suggestionLabel.textContent = 'Top MNCs to Apply';
                    suggestionValue.textContent = result.suggestions;
                }

                // Show salary
                if (result.salary) {
                    salaryContainer.style.display = 'block';
                    // Format salary: ₹ 3,50,000
                    const formattedSalary = new Intl.NumberFormat('en-IN', {
                        style: 'currency',
                        currency: 'INR',
                        maximumFractionDigits: 0
                    }).format(result.salary);
                    salaryValue.textContent = formattedSalary;
                } else {
                    salaryContainer.style.display = 'none';
                }
            } else {
                statusTitle.textContent = result.status_text || 'Not Placed';
                statusTitle.className = 'status-title status-not-placed';
                salaryContainer.style.display = 'none';
                
                if (result.suggestions) {
                    suggestionContainer.style.display = 'block';
                    suggestionLabel.textContent = 'Suggestions to Improve';
                    suggestionValue.textContent = result.suggestions;
                }
            }

            // Animate probability
            const probPct = Math.round(result.probability * 100);
            probValue.textContent = `${probPct}%`;
            
            // Trigger reflow for animation
            void probFill.offsetWidth;
            probFill.style.width = `${probPct}%`;

            // Change progress bar color based on probability
            if (probPct < 40) {
                probFill.style.background = 'linear-gradient(90deg, #ff3366, #ff0055)';
            } else if (probPct < 70) {
                probFill.style.background = 'linear-gradient(90deg, #ffaa00, #ff7700)';
            } else {
                probFill.style.background = 'linear-gradient(90deg, #00f0ff, #00ff88)';
            }
        }, 1200); // Artificial delay to show sleek loading state
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || 'Something went wrong during prediction.');
        }

        processResult(result);

    } catch (error) {
        // If the Python server isn't running and you are presenting offline:
        if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
            console.log("Offline mode: Simulating prediction locally!");
            
            // Sync with backend logic for Percentage / CGPA ranges
            let ssc_p = parseFloat(data.ssc_p || 0);
            let hsc_p = parseFloat(data.hsc_p || 0);
            let deg_p = parseFloat(data.degree_p || 0);

            if (ssc_p <= 10.0 && ssc_p > 0) ssc_p *= 10;
            if (hsc_p <= 10.0 && hsc_p > 0) hsc_p *= 10;
            if (deg_p <= 10.0 && deg_p > 0) deg_p *= 10;

            const avg_score = (ssc_p + hsc_p + deg_p) / 3.0;
            
            let prob = 0;
            let placed = 0;
            let salary = null;
            let suggestions = "";
            let status_text = "";
            
            if (avg_score < 50) {
                placed = 0;
                prob = 0.35 + (avg_score / 500); // 35% - 44%
                status_text = "Not Placed";
                suggestions = "Suggestions to Improve: Your academic scores are quite low. Focus heavily on upskilling, doing technical certifications (AWS, Azure), building practical projects, and enhancing your coding skills on LeetCode/HackerRank.";
            } else if (avg_score <= 80) {
                placed = 1;
                prob = 0.60 + ((avg_score - 50) / 300); // 60% - 70%
                status_text = "Placed (Average)";
                suggestions = "Apply to Top Service MNCs: TCS, Infosys, Wipro, Cognizant, Tech Mahindra. You have a decent average! Focus on company-specific aptitude and interview prep.";
                salary = 300000 + (avg_score * 1000);
            } else {
                placed = 1;
                prob = 0.85 + ((avg_score - 80) / 200); // 85% - 95%
                status_text = "Placed";
                suggestions = "Apply to Top Product MNCs: Microsoft, Amazon, Google, IBM, Capgemini, Accenture. Your excellent academic record makes you highly competitive! Keep preparing for advanced technical interviews.";
                salary = 500000 + (avg_score * 2000);
            }

            prob = Math.min(prob, 0.99); // max probability
            
            processResult({
                placed: placed,
                probability: prob,
                salary: salary,
                suggestions: suggestions,
                status_text: status_text
            });
        } else {
            // Show real ML errors (e.g., CSV is missing from the Python script)
            loadingState.classList.add('hidden');
            initialMsg.classList.remove('hidden');
            errorMsg.textContent = error.message;
        }
    } finally {
        btn.disabled = false;
    }
});
