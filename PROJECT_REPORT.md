# AI Student Attendance Analyzer
## Project Report

**Organization:** Data Alcott Systems  
**Task ID:** AI-LT-009  
**Student Code:** DAS016792  
**Domain:** Data Science

### 1. Introduction
The AI Student Attendance Analyzer is an educational analytics application
designed to analyze student attendance behavior and identify students who may
be at risk of falling below institutional attendance requirements. Attendance
patterns are visualized through charts, while machine learning is used to
estimate student risk from profile information.

### 2. Objectives
- Analyze student attendance records.
- Visualize daily and monthly attendance trends.
- Identify students with attendance below 75%.
- Train and evaluate a Random Forest classification model.
- Show feature importance and generate student recommendations.

### 3. Methodology
Sample student and attendance records are stored in CSV files and processed
using Pandas and NumPy. Attendance percentages are calculated from daily
records. A Random Forest classifier is trained using year of study, CGPA,
distance from campus, hostel status, part-time job status, and extracurricular
activity. The dataset is divided into training and testing subsets. Model
accuracy is calculated on the test data.

The Flask interface displays summary statistics and trend charts. Users can
enter a student profile and attendance percentage to receive a risk prediction
and recommendation.

### 4. Results and Features
The application presents total student count, average attendance, and
students below the 75% threshold. It includes attendance distribution,
daily trend, and monthly trend visualizations. The student record page shows
attendance values and risk labels. The model report displays test accuracy
and feature importance.

### 5. Conclusion
This project demonstrates how data analytics and machine learning can support
attendance monitoring and early identification of students who may need help.
The current data is synthetic and the model is a demonstration prototype.
For reliable real-world prediction, it must be trained and validated using
consented, institution-specific historical data and appropriate target labels.

### 6. Future Scope
Possible improvements include real-time attendance integration, automatic
alerts, secure student login, database storage, and personalized intervention
tracking.
