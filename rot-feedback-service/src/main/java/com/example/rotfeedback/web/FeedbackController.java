package com.example.rotfeedback.web;

import com.example.rotfeedback.dto.FeedbackRequest;
import com.example.rotfeedback.dto.FeedbackResponse;
import com.example.rotfeedback.service.RotFeedbackService;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping
public class FeedbackController {

    private final RotFeedbackService rotFeedbackService;

    public FeedbackController(RotFeedbackService rotFeedbackService) {
        this.rotFeedbackService = rotFeedbackService;
    }

    /** Contract aligned with Python {@code build_feedback_async}: POST /v1/feedback */
    @PostMapping("/v1/feedback")
    public FeedbackResponse feedback(@RequestBody FeedbackRequest request) {
        return rotFeedbackService.analyze(request);
    }
}
