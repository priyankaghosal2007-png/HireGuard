// HireGuard client-side interactivity: mobile menu, sample autofill, and form validation.

document.addEventListener("DOMContentLoaded", () => {
  // Mobile Navigation Toggle
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      navLinks.classList.toggle("open");
    });
  }

  // Sample Quick-Fill Buttons on Detection Page
  const fillGenuineBtn = document.getElementById("fillGenuineSample");
  const fillFraudBtn = document.getElementById("fillFraudSample");

  const setFieldValues = (values) => {
    Object.entries(values).forEach(([id, val]) => {
      const el = document.getElementById(id);
      if (el) {
        el.value = val;
      }
    });
  };

  if (fillGenuineBtn) {
    fillGenuineBtn.addEventListener("click", () => {
      setFieldValues({
        title: "Software Engineering Intern (Backend)",
        company_name: "BluePeak Cloud Technologies Pvt. Ltd.",
        location: "Bengaluru, Karnataka (Hybrid)",
        salary: "INR 25,000 - 30,000 / month",
        company_website: "https://www.bluepeakcloud.com",
        employment_type: "Internship",
        description:
          "BluePeak Cloud Technologies is hiring a 6-month Backend Engineering Intern to work with our platform engineering team. Responsibilities include building REST APIs in Python and Flask, writing unit tests, optimizing SQL queries, and collaborating in Agile code reviews. Candidates should have foundational knowledge of Python, Git, and relational databases. Selection involves an online coding assessment followed by two technical interviews. Apply exclusively through our official careers portal.",
      });
    });
  }

  if (fillFraudBtn) {
    fillFraudBtn.addEventListener("click", () => {
      setFieldValues({
        title: "Urgent Data Entry & Work From Home Internship",
        company_name: "Global QuickEarn Solutions",
        location: "Remote / Work From Home",
        salary: "Rs 45,000 per week",
        company_website: "",
        employment_type: "Internship",
        description:
          "URGENT HIRING!! Earn Rs 45,000 per week working just 2 hours daily from home! No interview and no experience needed — 100% job guarantee with immediate joining. Limited slots available today! Interested candidates must pay a refundable registration fee of Rs 1,499 via UPI / Paytm for training kit verification and send Aadhaar and bank account details directly on WhatsApp or hrquickearn2026@gmail.com!",
      });
    });
  }

  // Client-side Validation on Job Detection Form
  const jobForm = document.getElementById("jobDetectionForm");
  if (jobForm) {
    jobForm.addEventListener("submit", (event) => {
      const title = (document.getElementById("title")?.value || "").trim();
      const company = (document.getElementById("company_name")?.value || "").trim();
      const location = (document.getElementById("location")?.value || "").trim();
      const description = (document.getElementById("description")?.value || "").trim();
      const website = (document.getElementById("company_website")?.value || "").trim();
      const clientErrorBox = document.getElementById("clientValidationError");

      const messages = [];
      if (title.length < 3) messages.push("Job title must be at least 3 characters.");
      if (company.length < 2) messages.push("Company name must be at least 2 characters.");
      if (location.length < 2) messages.push("Location is required.");
      if (description.length < 30) messages.push("Job description must be at least 30 characters.");
      if (website && /^(javascript|data|vbscript):/i.test(website)) {
        messages.push("Company website contains an invalid URL scheme.");
      }

      if (messages.length > 0) {
        event.preventDefault();
        if (clientErrorBox) {
          clientErrorBox.textContent = messages.join(" ");
          clientErrorBox.style.display = "block";
        }
      } else if (clientErrorBox) {
        clientErrorBox.style.display = "none";
      }
    });
  }
});
