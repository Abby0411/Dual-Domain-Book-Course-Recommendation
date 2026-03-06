# Dual Domain Book–Course Recommendation System

A **cross-domain recommendation system** that recommends **online courses based on books read by a user**, using **Heterogeneous Graph Neural Networks (HGNN)** and **semantic embeddings**.

This project demonstrates how **knowledge from one domain (books)** can be transferred to another domain **(courses)** to generate intelligent learning recommendations.

---

## Project Overview

Traditional recommendation systems operate within a single domain. However, users often interact with multiple knowledge sources such as books, courses, and tutorials.

This project introduces a **dual-domain recommendation framework** that connects these domains using a **heterogeneous graph structure** and **semantic similarity modeling**.

The system analyzes relationships between:

* Users
* Books
* Courses

and predicts **relevant courses for users based on their book preferences**.

---

## System Architecture

The system consists of two major components:

### Backend (Recommendation Engine)

Responsible for:

* Data preprocessing
* Graph construction
* Cross-domain similarity computation
* Course recommendation generation

Main file:

```
Backend/book_to_course_recommender.py
```

Datasets used:

* `books.csv`
* `coursea_data.csv`
* `user_book_edges.csv`
* `user_course_edges.csv`
* `book_course_edges.csv`

---

### Frontend (Web Interface)

Provides a simple interface where users can:

* Register and login
* Submit book interests
* Receive recommended courses
* Provide feedback

Built using:

* **Flask**
* **HTML Templates**

Main file:

```
Frontend/course_recommendation/app.py
```

---

## Technologies Used

* Python
* Flask
* Sentence-BERT
* Heterogeneous Graph Neural Networks (HGNN)
* Pandas
* NumPy
* HTML / CSS

---

## Project Structure

```
Dual-Domain-Book-Course-Recommendation
│
├── Backend
│   ├── book_to_course_recommender.py
│   ├── books.csv
│   ├── coursea_data.csv
│   ├── user_book_edges.csv
│   ├── user_course_edges.csv
│   └── book_course_edges.csv
│
├── Frontend
│   └── course_recommendation
│       ├── app.py
│       ├── courses.csv
│       └── templates
│           ├── login.html
│           ├── register.html
│           ├── result.html
│           └── review.html
│
└── archive
    └── coursea_data.csv
```

---

## How to Run the Project

### 1. Clone the Repository

```
git clone https://github.com/Abby0411/Dual-Domain-Book-Course-Recommendation.git
```

### 2. Navigate to Project Folder

```
cd Dual-Domain-Book-Course-Recommendation
```

### 3. Install Dependencies

```
pip install -r requirements.txt
```

### 4. Run the Application

```
python Frontend/course_recommendation/app.py
```

### 5. Open in Browser

```
http://127.0.0.1:5000
```

---

## Key Features

* Cross-domain recommendation (Books → Courses)
* Heterogeneous graph modeling
* Semantic similarity using text embeddings
* User login and interaction interface
* Personalized recommendation generation

---

## Research Motivation

Educational platforms often struggle to recommend learning resources across different knowledge sources.

This project addresses that challenge by:

* Modeling relationships between heterogeneous entities
* Leveraging semantic embeddings
* Enabling knowledge transfer between domains

---

## Future Enhancements

* Integration of transformer-based recommendation models
* Temporal behavior modeling
* Larger datasets for training
* Deployment using cloud infrastructure

---

## Author

**Abiramasundari S**
B.Tech Information Technology

---

## License

This project is intended for **academic and research purposes**.
