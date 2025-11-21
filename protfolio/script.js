// script.js

function showSection(id) {
  document.querySelectorAll('.content-section').forEach(section => {
    section.classList.remove('active');
  });
  document.getElementById(id).classList.add('active');
}

// Toggle Sidebar Show/Hide
document.getElementById('toggleBtn').addEventListener('click', function() {
  document.getElementById('sidebar').classList.toggle('active');
});


const typed = new Typed(".typed-text", {
  strings: ["Computer Science Student",  "E-Commerce Amazon Drop Shipping "],
  typeSpeed: 60,
  backSpeed: 40,
  loop: true
});
