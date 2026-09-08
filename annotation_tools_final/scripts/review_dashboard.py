#!/usr/bin/env python3
"""
Review Dashboard for Skeleton Annotations
=========================================
A local web server to review, edit, and approve LLM-generated annotations.

Usage:
    python annotation_tools_final/scripts/review_dashboard.py
    Then open http://localhost:8000 in your browser.
"""

import os
import sys
import json
import glob
import http.server
import socketserver
import urllib.parse
from pathlib import Path

# Configuration
PORT = 8000
ANNOTATION_DIR = "annotation_tools_final/raw_responses"
GIF_ROOT = "annotation_bone"
FINAL_OUTPUT = "annotation_tools_final/final_annotations.json"

class ReviewHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        # Serve the main dashboard page
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(self.get_dashboard_html().encode('utf-8'))
            return
            
        # API: List all annotations
        if self.path == '/api/annotations':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            data = []
            files = sorted(glob.glob(os.path.join(ANNOTATION_DIR, "*.json")))
            for f in files:
                try:
                    with open(f, 'r') as fp:
                        entry = json.load(fp)
                        entry['_filename'] = os.path.basename(f)
                        data.append(entry)
                except:
                    pass
            
            self.wfile.write(json.dumps(data).encode('utf-8'))
            return

        # Serve GIFs
        if self.path.startswith('/gifs/'):
            # URL: /gifs/GroupName/Pair_.../sample.gif
            # Real path: annotation_bone/GroupName/Pair_.../sample.gif
            rel_path = urllib.parse.unquote(self.path[6:]) # strip /gifs/
            file_path = os.path.join(GIF_ROOT, rel_path)
            
            if os.path.exists(file_path):
                self.send_response(200)
                self.send_header('Content-type', 'image/gif')
                self.end_headers()
                with open(file_path, 'rb') as f:
                    self.wfile.write(f.read())
                return
            else:
                self.send_error(404, f"File not found: {file_path}")
                return

        # Default static file serving (for css/js if needed, currently none)
        self.send_error(404)

    def do_POST(self):
        # API: Save annotation update
        if self.path == '/api/save':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                filename = data.get('_filename')
                if not filename:
                    raise ValueError("Missing filename")
                
                filepath = os.path.join(ANNOTATION_DIR, filename)
                if not os.path.exists(filepath):
                    self.send_error(404, "Annotation file not found")
                    return
                
                # Update file
                with open(filepath, 'w') as f:
                    # Remove _filename before saving
                    if '_filename' in data:
                        del data['_filename']
                    json.dump(data, f, indent=2)
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok"}).encode('utf-8'))
                
            except Exception as e:
                self.send_error(500, str(e))
            return
            
        # API: Export Final JSON
        if self.path == '/api/export':
            try:
                all_data = {}
                files = sorted(glob.glob(os.path.join(ANNOTATION_DIR, "*.json")))
                for f in files:
                    with open(f, 'r') as fp:
                        entry = json.load(fp)
                        
                        # Validate entry
                        if 'group' not in entry or 'pair_id' not in entry:
                            print(f"Skipping invalid file {f}: Missing keys")
                            continue

                        # Only export if not rejected (you can add a 'status' field logic later)
                        # For now export everything
                        # Key: Group/PairID
                        key = f"{entry['group']}/{entry['pair_id']}"
                        all_data[key] = entry['annotation']
                
                with open(FINAL_OUTPUT, 'w') as f:
                    json.dump(all_data, f, indent=2)
                    
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "exported", "path": FINAL_OUTPUT}).encode('utf-8'))
            except Exception as e:
                self.send_error(500, str(e))
            return

    def get_dashboard_html(self):
        return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Skeleton Annotation Review</title>
    <style>
        body { font-family: sans-serif; margin: 0; padding: 20px; background: #f0f2f5; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { text-align: center; color: #333; }
        
        .controls { text-align: right; margin-bottom: 20px; }
        .btn { padding: 8px 16px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer; }
        .btn:hover { background: #0056b3; }
        .btn-green { background: #28a745; }
        .btn-green:hover { background: #218838; }

        .card { background: white; padding: 20px; margin-bottom: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); display: flex; gap: 20px; }
        .visuals { flex: 1; display: flex; gap: 10px; overflow-x: auto; align-items: center; }
        .visuals img { width: 150px; height: 150px; object-fit: cover; border: 2px solid #ddd; border-radius: 4px; }
        .visuals img.outlier { border-color: red; }
        
        .editor { flex: 1; display: flex; flex-direction: column; gap: 10px; }
        .row { display: flex; gap: 10px; }
        .field { flex: 1; }
        label { display: block; font-weight: bold; margin-bottom: 5px; font-size: 0.9em; color: #555; }
        input[type="text"], textarea, select { width: 100%; padding: 8px; border: 1px solid #ddd; border-radius: 4px; box-sizing: border-box; }
        textarea { resize: vertical; min-height: 80px; }
        
        .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; color: white; }
        .badge-High { background: #28a745; }
        .badge-Partial { background: #ffc107; color: black; }
        .badge-Low { background: #dc3545; }
        
        .status-bar { padding: 10px; background: #e9ecef; border-radius: 4px; display: none; margin-bottom: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Skeleton Annotation Review</h1>
        <div class="controls">
            <button class="btn btn-green" onclick="exportData()">Export Final JSON</button>
        </div>
        <div id="status-bar" class="status-bar"></div>
        <div id="list">Loading...</div>
    </div>

    <script>
        let annotations = [];

        async function loadData() {
            const res = await fetch('/api/annotations');
            annotations = await res.json();
            render();
        }

        function render() {
            const list = document.getElementById('list');
            list.innerHTML = '';
            
            // Sort: Low consistency first
            annotations.sort((a, b) => {
                const map = { 'Low': 0, 'Partial': 1, 'High': 2, 'Unknown': 3 };
                const cA = a.annotation.consistency || 'Unknown';
                const cB = b.annotation.consistency || 'Unknown';
                return map[cA] - map[cB];
            });

            annotations.forEach((item, index) => {
                const el = document.createElement('div');
                el.className = 'card';
                
                // Visuals (GIFs)
                let visualsHtml = '';
                item.samples.forEach(sample => {
                    const isOutlier = (item.annotation.outliers || []).includes(sample);
                    const cls = isOutlier ? 'outlier' : '';
                    // Path construction: /gifs/GroupName/Pair_ID/sample
                    const gifUrl = `/gifs/${item.group}/${item.pair_id}/${sample}`;
                    visualsHtml += `<div style="text-align:center"><img src="${gifUrl}" class="${cls}" title="${sample}"><br><small>${sample}</small></div>`;
                });

                // Editor
                const ann = item.annotation;
                
                el.innerHTML = `
                    <div class="visuals">
                        ${visualsHtml}
                    </div>
                    <div class="editor">
                        <div class="row">
                            <div class="field">
                                <label>Group / Pair</label>
                                <div><strong>${item.group}</strong> <br> ${item.pair_id}</div>
                            </div>
                            <div class="field">
                                <label>Consistency</label>
                                <select onchange="updateField(${index}, 'consistency', this.value)" style="background:${getConsistencyColor(ann.consistency)}">
                                    <option value="High" ${ann.consistency === 'High' ? 'selected' : ''}>High</option>
                                    <option value="Partial" ${ann.consistency === 'Partial' ? 'selected' : ''}>Partial</option>
                                    <option value="Low" ${ann.consistency === 'Low' ? 'selected' : ''}>Low</option>
                                </select>
                            </div>
                        </div>
                        <div class="field">
                            <label>Short Label</label>
                            <input type="text" value="${ann.short_label || ''}" onchange="updateField(${index}, 'short_label', this.value)">
                        </div>
                        <div class="field">
                            <label>Description</label>
                            <textarea onchange="updateField(${index}, 'description', this.value)">${ann.description || ''}</textarea>
                        </div>
                        <div style="text-align:right">
                             <button class="btn" onclick="saveItem(${index})">Save</button>
                        </div>
                    </div>
                `;
                list.appendChild(el);
            });
        }
        
        function getConsistencyColor(val) {
            if(val === 'High') return '#d4edda';
            if(val === 'Partial') return '#fff3cd';
            if(val === 'Low') return '#f8d7da';
            return 'white';
        }

        function updateField(index, field, value) {
            annotations[index].annotation[field] = value;
        }

        async function saveItem(index) {
            const item = annotations[index];
            const btn = document.querySelectorAll('.card')[index].querySelector('button');
            const originalText = btn.innerText;
            btn.innerText = 'Saving...';
            
            try {
                const res = await fetch('/api/save', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(item)
                });
                if(res.ok) {
                    btn.innerText = 'Saved!';
                    setTimeout(() => btn.innerText = originalText, 1000);
                } else {
                    btn.innerText = 'Error';
                    alert('Save failed');
                }
            } catch(e) {
                console.error(e);
                alert('Save failed: ' + e);
            }
        }
        
        async function exportData() {
            const statusBar = document.getElementById('status-bar');
            statusBar.innerText = 'Exporting...';
            statusBar.style.display = 'block';
            
            try {
                const res = await fetch('/api/export', { method: 'POST' });
                const data = await res.json();
                statusBar.innerText = 'Successfully exported to: ' + data.path;
                statusBar.style.background = '#d4edda';
            } catch(e) {
                statusBar.innerText = 'Export error: ' + e;
                statusBar.style.background = '#f8d7da';
            }
        }

        loadData();
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    with socketserver.TCPServer(("", PORT), ReviewHandler) as httpd:
        print(f"Serving review dashboard at http://localhost:{PORT}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
