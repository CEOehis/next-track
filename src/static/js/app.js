// NextTrack Application Logic

// API Configuration
const API_BASE = window.location.origin; // Uses relative path since it's served by the same FastAPI instance

// State
let listeningHistory = []; // Array of Spotify track objects

// DOM Elements
const searchInput = document.getElementById('trackSearch');
const searchResults = document.getElementById('searchResults');
const historyList = document.getElementById('historyList');
const generateBtn = document.getElementById('generateBtn');
const formError = document.getElementById('formError');

// Result States
const states = {
    initial: document.getElementById('resultInitialState'),
    loading: document.getElementById('resultLoadingState'),
    success: document.getElementById('resultSuccessState'),
    error: document.getElementById('resultErrorState')
};

// --- Initialization ---

document.addEventListener('DOMContentLoaded', () => {
    initializeSliders();
    setupEventListeners();
});

function setupEventListeners() {
    // Search input debounce and handler
    let debounceTimer;
    searchInput.addEventListener('input', (e) => {
        clearTimeout(debounceTimer);
        const query = e.target.value.trim();

        if (query.length < 2) {
            hideSearchResults();
            return;
        }

        debounceTimer = setTimeout(() => {
            searchSpotifyTracks(query);
        }, 500);
    });

    // Hide search results when clicking outside
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.search-container')) {
            hideSearchResults();
        }
    });

    // Generate recommendation
    generateBtn.addEventListener('click', fetchRecommendation);

    // Restart/Clear target
    document.getElementById('restartBtn').addEventListener('click', () => {
        switchState('initial');
    });

    // Retry on error
    document.getElementById('retryBtn').addEventListener('click', () => {
        switchState('initial');
    });

    // Reset preferences
    document.getElementById('resetPrefs').addEventListener('click', resetPreferences);
}

// --- Sliders Logic ---

function initializeSliders() {
    const sliders = [
        'diversity', 'energy_shift', 'valence_shift',
        'genre_strictness', 'recency_bias', 'tempo_match'
    ];

    sliders.forEach(id => {
        const input = document.getElementById(`pref-${id}`);
        const display = document.getElementById(`val-${id}`);

        input.addEventListener('input', (e) => {
            let val = parseFloat(e.target.value).toFixed(1);
            // Handle specific formatting if needed (e.g. + for positive shifts)
            if (['energy_shift', 'valence_shift', 'recency_bias'].includes(id) && val > 0) {
                val = '+' + val;
            }
            display.textContent = val;
        });
    });
}

function resetPreferences() {
    const defaults = {
        'diversity': '0.5',
        'energy_shift': '0.0',
        'valence_shift': '0.0',
        'genre_strictness': '0.5',
        'recency_bias': '0.0',
        'tempo_match': '0.5'
    };

    for (const [id, val] of Object.entries(defaults)) {
        const input = document.getElementById(`pref-${id}`);
        const display = document.getElementById(`val-${id}`);
        input.value = val;
        display.textContent = val;
    }
}

function getPreferences() {
    return {
        diversity: parseFloat(document.getElementById('pref-diversity').value),
        energy_shift: parseFloat(document.getElementById('pref-energy_shift').value),
        valence_shift: parseFloat(document.getElementById('pref-valence_shift').value),
        genre_strictness: parseFloat(document.getElementById('pref-genre_strictness').value),
        recency_bias: parseFloat(document.getElementById('pref-recency_bias').value),
        tempo_match: parseFloat(document.getElementById('pref-tempo_match').value)
    };
}

// --- Search and History Logic ---

async function searchSpotifyTracks(query) {
    try {
        const response = await fetch(`${API_BASE}/search?q=${encodeURIComponent(query)}`);

        if (!response.ok) throw new Error('Search failed');

        const data = await response.json();
        renderSearchResults(data.tracks);

    } catch (error) {
        console.error('Search error:', error);
        showError('Search failed to connect to server');
    }
}

function renderSearchResults(tracks) {
    searchResults.innerHTML = '';

    if (!tracks || tracks.length === 0) {
        searchResults.innerHTML = '<div class="search-item"><span class="text-muted">No tracks found.</span></div>';
    } else {
        tracks.forEach(track => {
            const item = document.createElement('div');
            item.className = 'search-item';

            // Get smallest image for thumbnail
            const imgUrl = track.album?.images?.[track.album.images.length - 1]?.url || 'https://via.placeholder.com/40';

            const artists = track.artists.map(a => a.name).join(', ');

            item.innerHTML = `
                <img src="${imgUrl}" alt="Album Art">
                <div class="search-item-info">
                    <div class="search-item-title">${track.name}</div>
                    <div class="search-item-artist">${artists}</div>
                </div>
            `;

            item.addEventListener('click', () => {
                addToHistory(track);
                hideSearchResults();
                searchInput.value = '';
            });

            searchResults.appendChild(item);
        });
    }

    searchResults.classList.remove('hidden');
}

function hideSearchResults() {
    searchResults.classList.add('hidden');
}

function addToHistory(track) {
    // Check if already in history
    if (listeningHistory.some(t => t.id === track.id)) {
        showError('Track already in history');
        return;
    }

    listeningHistory.push(track);
    renderHistory();
    updateGenerateBtn();
    clearError();
}

function removeFromHistory(trackId) {
    listeningHistory = listeningHistory.filter(t => t.id !== trackId);
    renderHistory();
    updateGenerateBtn();
}

function renderHistory() {
    if (listeningHistory.length === 0) {
        historyList.innerHTML = `
            <div class="empty-state">
                <i class="ph ph-ghost"></i>
                <p>No tracks added yet. Search above to build your seed.</p>
            </div>
        `;
        return;
    }

    historyList.innerHTML = '';

    listeningHistory.forEach(track => {
        const item = document.createElement('div');
        item.className = 'history-item';

        const imgUrl = track.album?.images?.[track.album.images.length - 1]?.url || 'https://via.placeholder.com/48';
        const artists = track.artists.map(a => a.name).join(', ');

        item.innerHTML = `
            <img src="${imgUrl}" alt="Album Art">
            <div class="history-info">
                <h4>${track.name}</h4>
                <p><i class="ph-fill ph-music-notes"></i> ${artists}</p>
            </div>
            <button class="remove-btn" onclick="removeFromHistory('${track.id}')" title="Remove track">
                <i class="ph ph-x"></i>
            </button>
        `;

        historyList.appendChild(item);
    });
}

function updateGenerateBtn() {
    if (listeningHistory.length > 0) {
        generateBtn.removeAttribute('disabled');
    } else {
        generateBtn.setAttribute('disabled', 'true');
    }
}

// --- UI State Management ---

function switchState(stateName) {
    Object.values(states).forEach(el => el.classList.remove('active'));
    states[stateName].classList.add('active');
}

function showError(msg) {
    formError.textContent = msg;
    setTimeout(clearError, 5000);
}

function clearError() {
    formError.textContent = '';
}

// --- API Recommendations ---

async function fetchRecommendation() {
    if (listeningHistory.length === 0) return;

    clearError();
    switchState('loading');

    try {
        const trackIds = listeningHistory.map(t => t.id);
        const prefs = getPreferences();

        const payload = {
            listening_history: trackIds,
            preferences: prefs
        };

        const response = await fetch(`${API_BASE}/recommend`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Failed to fetch recommendation');
        }

        const data = await response.json();
        renderSuccess(data);

    } catch (error) {
        console.error('Recommendation Error:', error);
        document.getElementById('errorDescription').textContent = error.message;
        switchState('error');
    }
}

function renderSuccess(data) {
    // Expected structure based on FastAPI response model
    const metadata = data.metadata;
    const reasoning = data.reasoning;

    // Set match confidence percentage
    const matchPercent = Math.round(data.confidence * 100);
    document.getElementById('confidenceScore').textContent = matchPercent + '%';

    // Update track details
    document.getElementById('trackTitle').textContent = metadata.title || 'Unknown Title';
    document.getElementById('trackArtist').textContent = metadata.artist || 'Unknown Artist';
    document.getElementById('trackAlbum').textContent = `${metadata.album || 'Unknown Album'} • ${metadata.year || ''}`;

    // Optional: Fetch album art if metadata doesn't contain it directly. 
    // Assuming metadata structure :
    if (metadata.album_art_url) {
        document.getElementById('albumArt').src = metadata.album_art_url;
    } else {
        // Fallback for missing album art
        document.getElementById('albumArt').src = 'https://via.placeholder.com/250x250?text=NextTrack';
    }

    // Inject embedded Spotify player
    const cleanId = data.track_id.split(':').pop();
    const playerEl = document.getElementById('spotifyPlayer');
    playerEl.src = `https://open.spotify.com/embed/track/${cleanId}?utm_source=generator&theme=0`;

    // Render Genres
    const genresContainer = document.getElementById('trackGenres');
    genresContainer.innerHTML = '';
    if (metadata.genres && metadata.genres.length > 0) {
        metadata.genres.slice(0, 3).forEach(genre => {
            const span = document.createElement('span');
            span.className = 'tag text-muted';
            span.textContent = genre;
            genresContainer.appendChild(span);
        });
    }

    // Render Reasoning
    document.getElementById('reasoningPrimary').textContent = reasoning.primary_match || 'Selected based on your listening history.';

    const secondaryList = document.getElementById('reasoningSecondary');
    secondaryList.innerHTML = '';
    if (reasoning.secondary_factors && reasoning.secondary_factors.length > 0) {
        reasoning.secondary_factors.forEach(factor => {
            const li = document.createElement('li');
            li.innerHTML = factor;
            secondaryList.appendChild(li);
        });
    }

    switchState('success');
}
